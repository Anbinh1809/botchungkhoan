import requests
import logging
import json
import time
from config import GROQ_API_KEYS, get_next_groq_client, get_groq_keys_count
from memory import get_recent_lessons

def get_multi_source_market_data():
    """Cào tin tức Crypto nóng nhất và xu hướng từ nhiều nguồn (CryptoCompare + CoinGecko)"""
    market_data = ""
    try:
        # Nguồn 1: CryptoCompare News
        url_news = "https://min-api.cryptocompare.com/data/v2/news/?lang=EN"
        res = requests.get(url_news, timeout=5).json()
        if res.get('Data'):
            news_list = [item['title'] for item in res['Data'][:7]]
            market_data += "LATEST NEWS:\n- " + "\n- ".join(news_list) + "\n\n"
            
        # Nguồn 2: CoinGecko Trending (Đo lường FOMO của đám đông)
        url_cg = "https://api.coingecko.com/api/v3/search/trending"
        cg_res = requests.get(url_cg, timeout=5).json()
        if 'coins' in cg_res:
            trending = [coin['item']['name'] for coin in cg_res['coins'][:5]]
            market_data += "TRENDING COINS (FOMO Indicator): " + ", ".join(trending)
            
        return market_data
    except Exception as e:
        logging.error(f"Lỗi lấy dữ liệu đa nguồn: {e}")
    return market_data

# Cache Groq sentiment để tránh gọi quá nhiều
_last_sentiment_score = 50
_last_sentiment_status = "Neutral"
_last_sentiment_time = 0
_groq_global_cooldown_until = 0
SENTIMENT_CACHE_TTL = 3600     # 1 tiếng mới đọc báo 1 lần

# BUG-09 FIX: Cache Groq chart analysis (5 phút/symbol) để tránh cạn quota
_groq_chart_cache = {}       # {"{symbol}_{signal_type}": (timestamp, (is_approved, reason))}
_GROQ_CHART_CACHE_TTL = 300  # 5 phút


def get_fear_and_greed_index():
    """
    Trí tuệ nhân tạo Đọc Tâm Lý (Sentiment Analysis).
    Sử dụng Sức mạnh của Groq AI để ĐỌC HIỂU tin tức.
    Giá trị trả về từ 0 (Sợ hãi tột độ) đến 100 (Tham lam tột độ).
    Cache 1 giờ để tiết kiệm Groq quota.
    """
    global _last_sentiment_score, _last_sentiment_status, _last_sentiment_time, _groq_global_cooldown_until
    
    # Dùng Cache nếu còn hiệu lực
    if time.time() - _last_sentiment_time < SENTIMENT_CACHE_TTL and _last_sentiment_time != 0:
        is_fud = "Extreme Fear" in _last_sentiment_status or "Hack" in _last_sentiment_status or "Crash" in _last_sentiment_status
        return _last_sentiment_score, _last_sentiment_status, is_fud
    
    # HIGH-03 FIX: Kiểm tra global cooldown trước khi gọi Groq
    if time.time() < _groq_global_cooldown_until:
        logging.debug("[Sentiment] Groq đang trong thời gian cooldown (429). Dùng cache.")
        is_fud = "Extreme Fear" in _last_sentiment_status or "Hack" in _last_sentiment_status or "Crash" in _last_sentiment_status
        return _last_sentiment_score, _last_sentiment_status, is_fud
    
    # 1. Thử dùng Não Bộ Groq Llama 3
    if GROQ_API_KEYS:
        news_text = get_multi_source_market_data()
        if news_text:
            max_retries = get_groq_keys_count()
            for attempt in range(max_retries):
                client, model_name = get_next_groq_client()
                if not client:
                    break
                try:
                    prompt = f"""
                    You are an expert cryptocurrency market sentiment analyzer.
                    Read the following latest global news and trending data:
                    {news_text}
                    
                    Based on these headlines, evaluate the overall market sentiment on a scale from 0 to 100.
                    (0 = Extreme Fear/Market Crash, 50 = Neutral, 100 = Extreme Greed/Bull Run).
                    Determine a short status: 'Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'.
                    Also, check if there is any major FUD (Hack, SEC sueing, War, Crash) that warrants a VETO to stop trading. Set 'is_veto' to true if trading should be paused.
                    Return ONLY a valid JSON format exactly like this, no markdown, no other text:
                    {{"score": 25, "status": "Extreme Fear", "is_veto": true}}
                    """
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1
                    )
                    
                    # Bóc tách JSON từ phản hồi của Groq
                    text_response = response.choices[0].message.content.replace('```json', '').replace('```', '').strip()
                    result = json.loads(text_response)
                    
                    score = int(result.get('score', 50))
                    status = result.get('status', 'Neutral') + " (Groq AI phân tích)"
                    is_veto = result.get('is_veto', False)
                    
                    if is_veto:
                        status = "🚨 EXTREME FUD VETO: " + status
                    
                    _last_sentiment_score = score
                    _last_sentiment_status = status
                    _last_sentiment_time = time.time()
                    
                    return score, status, is_veto
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "Rate limit" in error_str:
                        logging.warning(f"⚠️ Groq Key bị Rate Limit (429). Thử đổi Key khác... (Lần {attempt+1}/{max_retries})")
                        if attempt == max_retries - 1:
                            logging.error(f"❌ Tất cả Groq Keys đều bị 429. Khóa gọi API trong 60 giây.")
                            _groq_global_cooldown_until = time.time() + 60
                    else:
                        logging.error(f"Lỗi khi Groq đọc báo: {e}. Đang chuyển sang API dự phòng...")
                        break
    # 2. Hệ thống dự phòng (Fallback) nếu mất mạng hoặc hết Quota Groq
    try:
        url = "https://api.alternative.me/fng/?limit=1"
        response = requests.get(url, timeout=5)
        data = response.json()
        
        if data and 'data' in data and len(data['data']) > 0:
            fgi_value = int(data['data'][0]['value'])
            fgi_status = data['data'][0]['value_classification']
            
            _last_sentiment_score = fgi_value
            _last_sentiment_status = fgi_status + " (Alternative.me)"
            _last_sentiment_time = time.time()
            
            return fgi_value, fgi_status + " (Alternative.me)", (fgi_value < 20)
            
    except Exception as e:
        logging.error(f"Lỗi khi AI đọc Sentiment API dự phòng: {e}")
    
    is_fud_cache = "Extreme Fear" in _last_sentiment_status or "Hack" in _last_sentiment_status or "Crash" in _last_sentiment_status
    return _last_sentiment_score, _last_sentiment_status, is_fud_cache

def analyze_chart_with_groq(symbol, df, ml_prob, signal_type="BUY"):
    """
    Biến Groq thành Giám Đốc Phân Tích Kỹ Thuật (Technical Analyst).
    Truyền dữ liệu OHLCV và các chỉ báo kỹ thuật để Groq Llama 3 đưa ra quyết định duyệt lệnh cuối cùng.
    Cache 5 phút theo cặp (symbol, signal_type) để tiết kiệm quota Groq.
    """
    if not GROQ_API_KEYS:
        return True, "Không có API Key Groq, tự động duyệt lệnh."
    
    global _groq_global_cooldown_until
    if time.time() < _groq_global_cooldown_until:
        return True, "Groq đang cooldown, tự động duyệt lệnh."
        
    now = time.time()
    cache_key = f"{symbol}_{signal_type}"
    
    # Kiem tra cache
    if cache_key in _groq_chart_cache:
        cached_time, cached_result = _groq_chart_cache[cache_key]
        if now - cached_time < _GROQ_CHART_CACHE_TTL:
            return cached_result
        
    try:
        # Lấy 20 cây nến gần nhất (100 phút qua) để Groq đọc biểu đồ
        recent_df = df.tail(20).copy()
        
        # Trích xuất các dữ liệu quan trọng thành chuỗi văn bản
        chart_data = ""
        for index, row in recent_df.iterrows():
            time_str = row['timestamp'].strftime('%H:%M') if 'timestamp' in row else str(index)
            vwap_str = f", VWAP: {row['VWAP']:.2f}" if 'VWAP' in row else ""
            chart_data += f"[{time_str}] Close: {row['close']:.2f}, RSI: {row.get('RSI', 50):.2f}, MACD_Line: {row.get('MACD_line', 0):.2f}, MACD_Signal: {row.get('MACD_signal', 0):.2f}{vwap_str}\n"
        
        # Lấy dữ liệu bài học
        rsi_val = recent_df.iloc[-1].get('RSI', 50)
        macd_l = recent_df.iloc[-1].get('MACD_line', 0)
        macd_s = recent_df.iloc[-1].get('MACD_signal', 0)
        lessons_context = get_recent_lessons(rsi_val, macd_l, macd_s)
        
        # Xây dựng prompt
        prompt = f"""
        You are an expert crypto Technical Analyst. 
        I want to open a {signal_type} position for {symbol}.
        My AI ML model predicts a {ml_prob*100:.1f}% probability of success.
        
        Here is the recent 5-minute chart data (last 20 candles):
        {chart_data}
        
        Recent lessons learned from past losses (RAG Memory):
        {lessons_context}
        
        Do you approve this {signal_type} trade? 
        If the trend is clearly against this trade or RSI is in extreme danger zone, decline it.
        Return ONLY a JSON response in this exact format, with no markdown formatting:
        {{"approved": true, "reason": "Short explanation of why"}}
        """
        
        max_retries = get_groq_keys_count()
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
                
                text_response = response.choices[0].message.content.replace('```json', '').replace('```', '').strip()
                result = json.loads(text_response)
                
                is_approved = result.get('approved', True)
                reason = result.get('reason', 'Không có lý do')
                
                # Luu cache
                _groq_chart_cache[cache_key] = (now, (is_approved, reason))
                
                return is_approved, reason
                
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "Rate limit" in error_str:
                    logging.warning(f"⚠️ Groq Key bị Rate Limit (429) khi duyệt lệnh. Đổi Key... (Lần {attempt+1}/{max_retries})")
                    from config import set_groq_client_cooldown
                    set_groq_client_cooldown(client, 60)
                    time.sleep(1) # Backoff: Tránh bão táp dội vào Key tiếp theo
                    if attempt == max_retries - 1:
                        logging.error(f"❌ Tất cả Groq Keys đều bị 429. Khóa gọi API trong 60 giây.")
                        _groq_global_cooldown_until = time.time() + 60
                else:
                    logging.error(f"Lỗi khi nhờ Groq duyệt lệnh: {e}. Tự động bỏ qua lỗi và cho phép lệnh.")
                    return True, f"Lỗi Groq API: {e}"
        return True, "Hết lượt thử Groq API, mặc định duyệt lệnh."
            
    except Exception as e:
        logging.error(f"⚠️ Lỗi chung khi Groq Phân Tích Kỹ Thuật: {e}")
        return True, "Lỗi hệ thống, tự động Pass (Fallback)."
