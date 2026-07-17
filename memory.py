import json
import os
import time
import logging
import difflib
from config import GROQ_API_KEYS, get_next_groq_client, get_groq_keys_count
import numpy as np
from sklearn.neighbors import NearestNeighbors

MEMORY_FILE = 'memory.json'

def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"⚠️ Lỗi đọc memory file: {e}")
            return []
    return []

import threading

def save_memory_async(mem_list):
    def _save():
        try:
            with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
                json.dump(mem_list, f, indent=4, ensure_ascii=False)
        except Exception as e:
            logging.error(f"Lỗi lưu memory: {e}")
    threading.Thread(target=_save, daemon=True).start()

class RAGMemory:
    def __init__(self):
        self.memories = load_memory()
        
    def add_lesson(self, symbol, trade_type, rsi, macd_line, macd_signal, lesson):
        # Chống trùng lặp bài học (Deduplication) - Chỉ quét 100 bài học gần nhất để tránh lag
        recent_mems = self.memories[-100:]
        for m in recent_mems:
            if 'lesson' in m:
                similarity = difflib.SequenceMatcher(None, lesson, m['lesson']).ratio()
                # Nếu giống nhau > 85%, bỏ qua không lưu để tránh spam file json
                if similarity > 0.85:
                    logging.info(f"🧠 [RAG MEMORY] Bỏ qua bài học trùng lặp (Độ giống: {similarity*100:.0f}%).")
                    return
                    
        self.memories.append({
            'symbol': symbol,
            'type': trade_type,
            'rsi': rsi,
            'macd_line': macd_line,
            'macd_signal': macd_signal,
            'lesson': lesson,
            'timestamp': time.time()
        })
        if len(self.memories) > 1000000:
            self.memories = self.memories[-1000000:]
        save_memory_async(list(self.memories))
        
    def get_similar_lessons(self, rsi, macd_line, macd_signal, top_n=3):
        if not self.memories:
            return ""
        
        vectors = []
        valid_mems = []
        for m in self.memories:
            if 'rsi' in m and 'macd_line' in m and 'macd_signal' in m:
                try:
                    v = [float(m['rsi'])/100.0, float(m['macd_line']), float(m['macd_signal'])]
                    vectors.append(v)
                    valid_mems.append(m)
                except Exception as e:
                    pass
        
        if len(vectors) < 2:
            return "\n".join(f"- [{m.get('symbol', 'UNK')}] {m.get('lesson', '')}" for m in self.memories[-top_n:])
            
        X = np.array(vectors)
        query = np.array([float(rsi)/100.0, float(macd_line), float(macd_signal)])
        
        # Tối ưu hóa Vectorized Numpy cực nhanh thay cho thuật toán duyệt cây chậm chạp
        distances = np.linalg.norm(X - query, axis=1)
        k = min(top_n, len(vectors))
        indices = np.argsort(distances)[:k]
        
        results = []
        for idx in indices:
            m = valid_mems[idx]
            results.append(f"- [{m.get('symbol', 'UNK')}] {m.get('lesson', '')}")
            
        return "\n".join(results)

_rag_memory = RAGMemory()

def reflect_on_loss(symbol, trade_type, entry_price, close_price, loss_amount, rsi, macd_line, macd_signal):
    """Gọi Groq để rút ra bài học khi một lệnh bị lỗ (Stoploss)"""
    if not GROQ_API_KEYS:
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
                break
            except Exception as api_err:
                error_str = str(api_err)
                if "429" in error_str or "Rate limit" in error_str:
                    logging.warning(f"⚠️ Groq Key bị Rate Limit (429) ở bộ nhớ RAG. Đổi Key... (Lần {attempt+1}/{max_retries})")
                    from config import set_groq_client_cooldown
                    set_groq_client_cooldown(client, 60)
                    import time
                    time.sleep(1) # Backoff
                else:
                    raise api_err
        
        if not response:
            logging.error(f"❌ Tất cả Groq Keys đều bị 429 khi chạy RAG.")
            return
        text = response.choices[0].message.content.replace('```json', '').replace('```', '').strip()
        result = json.loads(text)
        
        lesson = result.get('lesson', "Lỗi kỹ thuật không xác định.")
        _rag_memory.add_lesson(symbol, trade_type, rsi, macd_line, macd_signal, lesson)
        
        logging.info(f"🧠 [RAG MEMORY] Đã ghi nhớ bối cảnh và rút ra bài học: {lesson}")
    except Exception as e:
        logging.error(f"Lỗi khi AI Tự phản tỉnh: {e}")

def get_recent_lessons(rsi, macd_line, macd_signal):
    """
    RAG Memory: Tìm các bài học trong quá khứ có bối cảnh kỹ thuật giống nhất với hiện tại.
    """
    return _rag_memory.get_similar_lessons(rsi, macd_line, macd_signal, top_n=3)
