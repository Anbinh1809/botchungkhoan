import ccxt
import time
import sys
import logging
from logging.handlers import RotatingFileHandler
from config import API_KEY, SECRET_KEY, SYMBOLS
from agents import ExecutionerAgent

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        RotatingFileHandler("bot.log", maxBytes=5_000_000, backupCount=3, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

def init_exchange(market_type):
    try:
        ex = ccxt.binance({
            'apiKey': API_KEY,
            'secret': SECRET_KEY,
            'enableRateLimit': True,
            'options': {'defaultType': market_type}
        })
        try:
            ex.load_markets()
        except Exception as e:
            logging.warning(f"⚠️ Lỗi load_markets ({market_type}): {e}")
            
        return ex
    except Exception as e:
        logging.error(f"Lỗi khởi tạo sàn {market_type}: {e}")
        return None

def run_arbitrage():
    logging.info("⚖️ KHỞI ĐỘNG MÁY IN TIỀN ĐỨNG IM (Funding Rate Arbitrage) ⚖️")
    
    ex_spot = init_exchange('spot')
    ex_future = init_exchange('future')
    
    if not ex_spot or not ex_future:
        logging.error("🛑 Không thể khởi tạo exchange. Kiểm tra lại API Key.")
        return
    
    if not API_KEY or "your_api_key" in API_KEY.lower():
        logging.warning("⚠️ Chưa cấu hình Binance API Key. Arbitrage sẽ chạy ở chế độ MÔ PHỎNG.")
        
    # Tạo ExecutionerAgent MỘT LẦN ngoài vòng lặp (BUG-05 FIX)
    executioner = ExecutionerAgent()
        
    MIN_FUNDING_RATE = 0.0005 # 0.05%
    active_arbitrage = {}
    
    while True:
        try:
            logging.info("🔍 Đang quét Funding Rate toàn sàn...")
            
            # TỐI ƯU HÓA: Lấy toàn bộ Funding Rate, Tickers và Balance 1 lần
            try:
                all_funding = ex_future.fetch_funding_rates(SYMBOLS)
                all_tickers = ex_future.fetch_tickers(SYMBOLS)
                balance = ex_spot.fetch_balance()
                usdt_free = balance.get('USDT', {}).get('free', 0)
            except Exception as e:
                logging.error(f"Lỗi lấy dữ liệu từ sàn: {e}")
                all_funding = {}
                all_tickers = {}
                usdt_free = 0
                
            for symbol in SYMBOLS:
                if symbol in active_arbitrage:
                    continue
                    
                funding_info = all_funding.get(symbol)
                if not funding_info: continue
                funding_rate = funding_info.get('fundingRate', 0)
                
                if funding_rate > MIN_FUNDING_RATE:
                    logging.info(f"🚨 PHÁT HIỆN KÈO THƠM: {symbol} có Funding Rate = {funding_rate*100:.3f}%!")
                    
                    # Tính toán số lượng coin động dựa trên số dư
                    alloc_usdt = min(500, max(10, usdt_free * 0.05)) if usdt_free > 0 else 50
                    try:
                        ticker = all_tickers.get(symbol, {})
                        current_price = ticker.get('last', 0)
                        if current_price > 0:
                            amount_coin = alloc_usdt / current_price
                            
                            logging.info(f"👉 MUA {alloc_usdt}$ {symbol} Spot + BÁN KHỐNG {alloc_usdt}$ {symbol} Future (Đòn bẩy 1x).")
                            
                            # Thực thi lệnh thật (dùng executioner đã tạo sẵn)
                            spot_success = executioner.execute_twap_order(ex_spot, symbol, 'buy', amount_coin, 'spot', chunks=1)
                            future_success = executioner.execute_twap_order(ex_future, symbol, 'sell', amount_coin, 'future', chunks=1)
                            
                            if spot_success and future_success:
                                active_arbitrage[symbol] = {
                                    'entry_funding': funding_rate,
                                    'alloc_usdt': alloc_usdt,
                                    'amount_coin': amount_coin,
                                    'time': time.time()
                                }
                            else:
                                logging.error(f"❌ Khớp lệnh Arbitrage thất bại cho {symbol}")
                    except Exception as e:
                        logging.error(f"Lỗi đặt lệnh Arbitrage {symbol}: {e}")
                    
            # Check chốt lời (Khi funding rate giảm)
            keys_to_remove = []
            for sym, data in active_arbitrage.items():
                funding_info = all_funding.get(sym)
                if funding_info:
                    current_funding = funding_info.get('fundingRate', 0)
                    if current_funding < 0.0001:
                        logging.info(f"✅ CHỐT LỜI ARBITRAGE {sym}. Funding đã giảm về {current_funding*100:.3f}%. Đóng cả 2 lệnh Spot và Future.")
                        
                        # Thực thi lệnh đóng (dùng executioner đã tạo sẵn)
                        try:
                            amount_coin = data.get('amount_coin', 0)
                            if amount_coin > 0:
                                executioner.execute_twap_order(ex_spot, sym, 'sell', amount_coin, 'spot', chunks=1)
                                executioner.execute_twap_order(ex_future, sym, 'buy', amount_coin, 'future', chunks=1, reduce_only=True)
                        except Exception as e:
                            logging.error(f"Lỗi đóng lệnh Arbitrage {sym}: {e}")
                            
                        keys_to_remove.append(sym)
                
            for k in keys_to_remove:
                del active_arbitrage[k]
                
            logging.info(f"💤 Arbitrage quét xong. Đang ăn lãi Funding {len(active_arbitrage)} đồng coin. Nghỉ ngơi 5 phút...")
            time.sleep(300) # Quét mỗi 5 phút thay vì 1 tiếng để bắt kịp biến động
            
        except Exception as e:
            logging.error(f"Lỗi Arbitrage: {e}")
            time.sleep(60)

if __name__ == "__main__":
    run_arbitrage()
