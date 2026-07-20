import json
import os
import time
import logging
import difflib
import math
import tempfile
import threading
from config import (
    EXTERNAL_AI_ENABLED,
    GROQ_API_KEYS,
    get_next_groq_client,
    get_groq_keys_count,
    record_ai_provider_failure,
    record_ai_provider_success,
    set_groq_client_cooldown,
)
import numpy as np

MEMORY_FILE = 'memory.json'
MEMORY_LIMIT = 50
REFLECTION_MIN_INTERVAL = 15
REFLECTION_COOLDOWN_SECONDS = 300
_memory_file_lock = threading.Lock()
_memory_write_generation = 0
_reflection_lock = threading.Lock()
_reflection_request_lock = threading.Lock()
_last_reflection_at = 0.0
_reflection_cooldown_until = 0.0


def _finite_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _is_rate_limit_error(exc):
    message = str(exc).lower()
    return '429' in message or 'rate limit' in message or 'quota' in message


def _local_loss_lesson(symbol, trade_type, rsi, macd_line, macd_signal):
    """Store an explainable lesson when external AI is intentionally disabled."""
    side = str(trade_type or '').upper()
    rsi = _finite_number(rsi, 50.0)
    macd_line = _finite_number(macd_line)
    macd_signal = _finite_number(macd_signal)

    if side == 'LONG' and rsi >= 70:
        return f"Không mở LONG {symbol} khi RSI đã quá cao; chờ giá hạ nhiệt hoặc tín hiệu mới."
    if side == 'SHORT' and rsi <= 30:
        return f"Không mở SHORT {symbol} khi RSI đã quá thấp; chờ giá hồi hoặc tín hiệu mới."
    if side == 'LONG' and macd_line <= macd_signal:
        return f"LONG {symbol} chỉ nên giữ khi MACD còn đồng thuận theo hướng tăng."
    if side == 'SHORT' and macd_line >= macd_signal:
        return f"SHORT {symbol} chỉ nên giữ khi MACD còn đồng thuận theo hướng giảm."
    return f"Giảm quy mô lệnh {symbol} khi tín hiệu kỹ thuật không còn đồng thuận sau khi vào lệnh."

def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not isinstance(data, list):
                    return []
                return [entry for entry in data if isinstance(entry, dict)][-MEMORY_LIMIT:]
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"⚠️ Lỗi đọc memory file: {e}")
            return []
    return []

def save_memory_async(mem_list):
    global _memory_write_generation
    snapshot = list(mem_list)[-MEMORY_LIMIT:] if isinstance(mem_list, list) else []
    with _memory_file_lock:
        _memory_write_generation += 1
        generation = _memory_write_generation

    def _save():
        temp_path = None
        try:
            with _memory_file_lock:
                if generation != _memory_write_generation:
                    return
                fd, temp_path = tempfile.mkstemp(
                    dir=os.path.dirname(os.path.abspath(MEMORY_FILE)),
                    prefix='.memory-',
                    suffix='.json.tmp',
                )
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(snapshot, f, indent=4, ensure_ascii=False, allow_nan=False)
                os.replace(temp_path, MEMORY_FILE)
        except (OSError, TypeError, ValueError) as e:
            logging.error(f"Lỗi lưu memory: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    threading.Thread(target=_save, daemon=True).start()

class RAGMemory:
    def __init__(self):
        self.memories = load_memory()
        self._lock = threading.RLock()
        
    def add_lesson(self, symbol, trade_type, rsi, macd_line, macd_signal, lesson):
        # Chống trùng lặp bài học (Deduplication) - Chỉ quét 100 bài học gần nhất để tránh lag
        lesson = str(lesson).strip()[:500]
        if not lesson:
            return
        entry = {
            'symbol': str(symbol),
            'type': str(trade_type),
            'rsi': _finite_number(rsi, 50.0),
            'macd_line': _finite_number(macd_line),
            'macd_signal': _finite_number(macd_signal),
            'rsi_bucket': int(min(9, max(0, _finite_number(rsi, 50.0) // 10))),
            'macd_direction': 1 if _finite_number(macd_line) >= _finite_number(macd_signal) else -1,
            'outcome': 'loss',
            'lesson': lesson,
            'timestamp': time.time(),
        }
        with self._lock:
            recent_mems = self.memories[-MEMORY_LIMIT:]
            for memory in recent_mems:
                similarity = difflib.SequenceMatcher(
                    None, lesson, str(memory.get('lesson', ''))
                ).ratio()
                if similarity > 0.85:
                    logging.info(
                        f"🧠 [RAG MEMORY] Bỏ qua bài học trùng lặp (Độ giống: {similarity*100:.0f}%)."
                    )
                    return

            self.memories.append(entry)
            self.memories = self.memories[-MEMORY_LIMIT:]
            snapshot = list(self.memories)
        save_memory_async(snapshot)
        
    def get_similar_lessons(self, rsi, macd_line, macd_signal, top_n=3):
        try:
            top_n = max(1, int(top_n))
        except (TypeError, ValueError):
            top_n = 3
        with self._lock:
            memories = list(self.memories)
        if not memories:
            return ""
        
        vectors = []
        valid_mems = []
        for m in memories:
            if isinstance(m, dict) and 'rsi' in m and 'macd_line' in m and 'macd_signal' in m:
                try:
                    v = [float(m['rsi'])/100.0, float(m['macd_line']), float(m['macd_signal'])]
                    if not all(np.isfinite(v)):
                        continue
                    vectors.append(v)
                    valid_mems.append(m)
                except (TypeError, ValueError):
                    continue
        
        if len(vectors) < 2:
            return "\n".join(
                f"- [{m.get('symbol', 'UNK')}] {m.get('lesson', '')}"
                for m in memories[-top_n:]
            )
            
        try:
            query = np.array([float(rsi)/100.0, float(macd_line), float(macd_signal)])
        except (TypeError, ValueError):
            return ""
        if not np.all(np.isfinite(query)):
            return ""
        X = np.array(vectors)
        
        # Tối ưu hóa Vectorized Numpy cực nhanh thay cho thuật toán duyệt cây chậm chạp
        distances = np.linalg.norm(X - query, axis=1)
        k = min(top_n, len(vectors))
        indices = np.argsort(distances)[:k]
        
        results = []
        for idx in indices:
            m = valid_mems[idx]
            results.append(f"- [{m.get('symbol', 'UNK')}] {m.get('lesson', '')}")
            
        return "\n".join(results)

    def get_context_penalty(self, symbol, rsi, macd_line, macd_signal):
        """Return a bounded numeric penalty for repeated losses in this context."""
        symbol = str(symbol or '').upper()
        rsi_value = _finite_number(rsi, 50.0)
        macd_value = _finite_number(macd_line)
        signal_value = _finite_number(macd_signal)
        rsi_bucket = int(min(9, max(0, rsi_value // 10)))
        macd_direction = 1 if macd_value >= signal_value else -1

        with self._lock:
            candidates = [
                memory for memory in self.memories[-MEMORY_LIMIT:]
                if isinstance(memory, dict)
                and str(memory.get('symbol', '')).upper() == symbol
            ]

        matches = 0
        for memory in candidates:
            try:
                stored_bucket = memory.get('rsi_bucket')
                if stored_bucket is None:
                    stored_bucket = int(min(9, max(0, _finite_number(memory.get('rsi'), 50.0) // 10)))
                stored_direction = memory.get('macd_direction')
                if stored_direction is None:
                    stored_direction = 1 if _finite_number(memory.get('macd_line')) >= _finite_number(memory.get('macd_signal')) else -1
                if abs(int(stored_bucket) - rsi_bucket) <= 1 and int(stored_direction) == macd_direction:
                    matches += 1
            except (TypeError, ValueError, OverflowError):
                continue

        penalty = min(0.25, matches * 0.05)
        return {
            'penalty': round(penalty, 4),
            'matches': matches,
            'symbol': symbol,
        }

_rag_memory = RAGMemory()

def reflect_on_loss(symbol, trade_type, entry_price, close_price, loss_amount, rsi, macd_line, macd_signal):
    """Gọi Groq để rút ra bài học khi một lệnh bị lỗ (Stoploss)"""
    global _last_reflection_at, _reflection_cooldown_until
    values = (entry_price, close_price, loss_amount, rsi, macd_line, macd_signal)
    if not all(math.isfinite(_finite_number(value, math.nan)) for value in values):
        return
    if not EXTERNAL_AI_ENABLED:
        lesson = _local_loss_lesson(symbol, trade_type, rsi, macd_line, macd_signal)
        _rag_memory.add_lesson(symbol, trade_type, rsi, macd_line, macd_signal, lesson)
        logging.info("[LOCAL MEMORY] Đã ghi nhận bài học theo luật: %s", lesson)
        return
    if not GROQ_API_KEYS:
        return
    now = time.time()
    with _reflection_lock:
        if now < _reflection_cooldown_until:
            logging.info("[RAG MEMORY] Reflection is in provider cooldown.")
            return
        if now - _last_reflection_at < REFLECTION_MIN_INTERVAL:
            logging.info("[RAG MEMORY] Reflection is rate-limited locally.")
            return
        _last_reflection_at = now
    if not _reflection_request_lock.acquire(blocking=False):
        return
    try:
        prompt = f"""
        You are an AI Trading Bot that just suffered a loss.
        Trade: {trade_type} {symbol}
        Entry: {entry_price}
        Close (Stoploss): {close_price}
        Loss: {loss_amount}$
        Technical Context at entry: RSI was {rsi}, MACD line was {macd_line}, MACD signal was {macd_signal}.
        
        Write a very short 1-sentence rule (in Vietnamese) to avoid this exact mistake in the future. 
        Focus ONLY on the technical indicators provided.
        Format JSON exactly like this: {{"lesson": "Không bao giờ MUA khi RSI đang quá cao (trên 70) và MACD cắt xuống."}}
        """
        max_retries = get_groq_keys_count()
        response = None
        for attempt in range(max_retries):
            client, model_name = get_next_groq_client(symbol, attempt)
            if not client:
                break
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                record_ai_provider_success(client)
                break
            except Exception as api_err:
                error_str = str(api_err)
                if "429" in error_str or "Rate limit" in error_str:
                    logging.warning(f"⚠️ Groq Key bị Rate Limit (429) ở bộ nhớ RAG. Đổi Key... (Lần {attempt+1}/{max_retries})")
                    set_groq_client_cooldown(client, REFLECTION_COOLDOWN_SECONDS)
                    logging.warning("[RAG MEMORY] Provider rate-limited; stopping reflection retries.")
                    break
                else:
                    record_ai_provider_failure(client, api_err)
                    raise api_err
        
        if not response:
            with _reflection_lock:
                _reflection_cooldown_until = time.time() + REFLECTION_COOLDOWN_SECONDS
            logging.error(f"❌ Không thể rút bài học AI cho lệnh thua hiện tại.")
            return
        text = response.choices[0].message.content.replace('```json', '').replace('```', '').strip()
        result = json.loads(text)
        
        lesson = result.get('lesson', "Lỗi kỹ thuật không xác định.")
        _rag_memory.add_lesson(symbol, trade_type, rsi, macd_line, macd_signal, lesson)
        
        logging.info(f"🧠 [RAG MEMORY] Đã ghi nhớ bối cảnh và rút ra bài học: {lesson}")
    except Exception as e:
        logging.error(f"Lỗi khi AI Tự phản tỉnh: {e}")
    finally:
        _reflection_request_lock.release()

def get_recent_lessons(rsi, macd_line, macd_signal):
    """
    RAG Memory: Tìm các bài học trong quá khứ có bối cảnh kỹ thuật giống nhất với hiện tại.
    """
    return _rag_memory.get_similar_lessons(rsi, macd_line, macd_signal, top_n=3)


def get_context_penalty(symbol, rsi, macd_line, macd_signal):
    """Expose a numeric, bounded memory signal for deterministic risk sizing."""
    return _rag_memory.get_context_penalty(symbol, rsi, macd_line, macd_signal)
