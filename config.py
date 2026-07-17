import os
import threading
import hashlib
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv('BINANCE_API_KEY')
SECRET_KEY = os.getenv('BINANCE_SECRET_KEY')

# Trí Tuệ Nhân Tạo Sinh Tạo (Groq Llama 3) - Băng chuyền xoay vòng API Key
raw_keys = os.getenv('GROQ_API_KEYS', os.getenv('GROQ_API_KEY', ''))
GROQ_API_KEYS = [{"type": "groq", "key": k.strip()} for k in raw_keys.split(',') if k.strip()]

openrouter_key = os.getenv('OPENROUTER_API_KEY')
if openrouter_key:
    GROQ_API_KEYS.append({"type": "openrouter", "key": openrouter_key})


sambanova_key = os.getenv('SAMBANOVA_API_KEY')
if sambanova_key:
    GROQ_API_KEYS.append({"type": "sambanova", "key": sambanova_key})

import time
_current_groq_key_idx = 0
_groq_lock = threading.Lock()

def set_groq_client_cooldown(client, seconds=60):
    if not client: return
    with _groq_lock:
        for key_info in GROQ_API_KEYS:
            if key_info["key"] == client.api_key:
                key_info["cooldown_until"] = time.time() + seconds
                break

def get_next_groq_client(symbol=None, attempt=0):
    global _current_groq_key_idx
    if not GROQ_API_KEYS:
        return None, None
        
    num_keys = len(GROQ_API_KEYS)
    now = time.time()
    
    with _groq_lock:
        for step in range(num_keys):
            if symbol:
                try:
                    sym_idx = SYMBOLS.index(symbol)
                except ValueError:
                    sym_idx = sum(ord(c) for c in symbol)
                key_idx = (sym_idx % num_keys + attempt + step) % num_keys
            else:
                key_idx = _current_groq_key_idx
                _current_groq_key_idx = (_current_groq_key_idx + 1) % num_keys
                
            key_info = GROQ_API_KEYS[key_idx]
            if "cooldown_until" not in key_info:
                key_info["cooldown_until"] = 0
                
            if now >= key_info["cooldown_until"]:
                break
        else:
            return None, None
            
    if key_info["type"] == "openrouter":
        return OpenAI(
            api_key=key_info["key"], 
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://127.0.0.1:5000",
                "X-Title": "BotChungKhoan"
            },
            max_retries=0
        ), "meta-llama/llama-3.3-70b-instruct:free"

    elif key_info["type"] == "sambanova":
        return OpenAI(
            api_key=key_info["key"], 
            base_url="https://api.sambanova.ai/v1",
            max_retries=0
        ), "Meta-Llama-3.3-70B-Instruct"
    else:
        return Groq(
            api_key=key_info["key"],
            max_retries=0
        ), "llama-3.3-70b-versatile"

def get_groq_keys_count():
    return len(GROQ_API_KEYS)

# Cấu hình bot (Đã chuyển sang Futures)
MARKET_TYPE = 'future'      # 'spot' hoặc 'future'
SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'DOGE/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT', 'AVAX/USDT', 'LINK/USDT', 'ORDI/USDT', 'WIF/USDT', 'OP/USDT', 'ARB/USDT', 'APT/USDT', 'SUI/USDT', 'SEI/USDT', 'TIA/USDT', 'NEAR/USDT', 'FET/USDT', 'INJ/USDT', 'PEPE/USDT', 'SHIB/USDT', 'BONK/USDT', 'GALA/USDT', 'SAND/USDT', 'RNDR/USDT', 'ATOM/USDT', 'DOT/USDT', 'LDO/USDT', 'FTM/USDT']
TIMEFRAME = '5m'
MACRO_TIMEFRAME = '1h' 

# Quản lý vốn động — HIGH-05 FIX: Giảm risk xuống để tránh over-leverage
# RISK_PER_TRADE_PCT × leverage = risk thực tế/lệnh
# VD: 2% × 20x = 40% account exposure/lệnh (mức an toàn cao nhất)
# Giả sử user đã hiểu rủi ro leverage, đặt ở mức có thể kiểm soát
RISK_PER_TRADE_PCT = 0.05   # 5% vốn/lệnh
MAX_DAILY_LOSS = 50.0   

# Quản lý rủi ro nâng cao (ATR Based)
ATR_SL_MULTIPLIER = 1.5   
ATR_TP_MULTIPLIER = 3.0   
TRAILING_STOP_PCT = 0.015 

# Chế độ Smart DCA (Nhồi lệnh bắt đáy)
MAX_DCA_STEPS = 3           
DCA_PRICE_DROP_PCT = 0.02   
DCA_MULTIPLIER = 1.5        
