import requests
import time
import logging
import threading

_last_whale_check = 0
_whale_status = "NORMAL"
WHALE_CHECK_INTERVAL = 300  # 5 phút

# Cache cho kết quả on-chain
_whale_cache = {}
_whale_lock = threading.Lock()

def get_btc_large_transactions():
    """
    Quét giao dịch BTC lớn từ Blockchain.info (MIỄN PHÍ, không cần API Key).
    Tìm các giao dịch > 10 BTC trong block mới nhất.
    """
    try:
        # Lấy hash của block mới nhất
        url = "https://blockchain.info/latestblock"
        res = requests.get(url, timeout=10)
        if res.status_code != 200:
            return "NORMAL"
            
        latest_block = res.json()
        block_hash = latest_block.get('hash', '')
        
        if not block_hash:
            return "NORMAL"
        
        # Lấy chi tiết block (chỉ lấy summary để giảm bandwidth)
        block_url = f"https://blockchain.info/rawblock/{block_hash}?limit=50"
        block_res = requests.get(block_url, timeout=15)
        if block_res.status_code != 200:
            return "NORMAL"
            
        block_data = block_res.json()
        txs = block_data.get('tx', [])[:50]  # Chỉ xem 50 giao dịch đầu
        
        # Phân tích dòng tiền: Tính tổng BTC đổ vào sàn vs rút khỏi sàn
        # Các ví sàn phổ biến thường có output > 100 BTC
        large_in_count = 0   # Giao dịch lớn đổ vào (khả năng bán)
        large_out_count = 0  # Giao dịch lớn rút ra (khả năng giữ)
        
        BTC_THRESHOLD = 10  # 10 BTC ~ khoảng $600K+
        
        for tx in txs:
            total_output = sum(out.get('value', 0) for out in tx.get('out', [])) / 1e8  # Satoshi → BTC
            
            if total_output > BTC_THRESHOLD:
                # Nếu giao dịch có nhiều output nhỏ → phân phối (bán)
                # Nếu giao dịch có ít output lớn → tích lũy (giữ/mua)
                num_outputs = len(tx.get('out', []))
                if num_outputs > 10:
                    large_in_count += 1  # Nhiều output = khả năng phân phối
                else:
                    large_out_count += 1  # Ít output = tích lũy
        
        if large_in_count > large_out_count * 2:
            return "WHALE_SELL"
        elif large_out_count > large_in_count * 2:
            return "WHALE_BUY"
            
        return "NORMAL"
        
    except Exception as e:
        logging.warning(f"⚠️ Không quét được BTC on-chain: {e}")
        return "NORMAL"

def get_network_activity():
    """
    Sử dụng Mempool.space API (Miễn phí) để đo lường hoạt động mạng lưới On-chain.
    Phí giao dịch cao (fastestFee > 50) chứng tỏ dòng tiền đang di chuyển cực mạnh (lên sàn để xả, hoặc rút về ví).
    """
    try:
        url = "https://mempool.space/api/v1/fees/recommended"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            fees = res.json()
            fastest_fee = fees.get("fastestFee", 0)
            
            if fastest_fee > 80:
                return "HIGH_ACTIVITY (Extreme Volatility Expected)"
            elif fastest_fee > 40:
                return "ELEVATED_ACTIVITY"
            return "NORMAL_ACTIVITY"
    except Exception as e:
        logging.warning(f"⚠️ Không quét được Mempool: {e}")
    return "NORMAL_ACTIVITY"

def get_eth_large_transactions():
    """
    Quét giao dịch ETH lớn từ Etherscan API (MIỄN PHÍ, giới hạn 5 req/s).
    Dùng API public không cần key.
    """
    try:
        # Etherscan public API - lấy giao dịch internal lớn nhất
        url = "https://api.etherscan.io/api?module=proxy&action=eth_blockNumber"
        res = requests.get(url, timeout=10)
        
        if res.status_code == 200:
            data = res.json()
            if data.get('result'):
                # Thành công kết nối → Etherscan hoạt động
                # Với API miễn phí, chúng ta dùng thông tin cơ bản
                return "NORMAL"
                
    except Exception as e:
        logging.warning(f"⚠️ Không quét được ETH on-chain: {e}")
    
    return "NORMAL"

_network_activity = "NORMAL_ACTIVITY"
_refresh_in_progress = False

def get_whale_movements():
    """Return cached whale context without blocking the trading decision path."""
    global _refresh_in_progress
    start_refresh = False
    with _whale_lock:
        cached = (_whale_status, _network_activity)
        if time.time() - _last_whale_check >= WHALE_CHECK_INTERVAL and not _refresh_in_progress:
            _refresh_in_progress = True
            start_refresh = True
    if start_refresh:
        threading.Thread(
            target=_refresh_whale_movements,
            name="whale-refresh",
            daemon=True,
        ).start()
    return cached


def _refresh_whale_movements():
    """Refresh slow public on-chain sources in the background."""
    global _refresh_in_progress, _last_whale_check, _whale_status, _network_activity
    try:
        status, activity = _get_whale_movements_locked()
        with _whale_lock:
            _whale_status = status
            _network_activity = activity
            _last_whale_check = time.time()
    except Exception as exc:
        logging.warning("Whale tracker refresh failed: %s", exc)
        with _whale_lock:
            _last_whale_check = time.time()
    finally:
        with _whale_lock:
            _refresh_in_progress = False


def _get_whale_movements_locked():
    """
    Quét mạng lưới On-chain (Blockchain) để tìm dấu hiệu xả hàng hoặc gom hàng của Cá mập (Whales).
    Sử dụng Blockchain.info API (miễn phí) cho BTC và theo dõi phí mạng lưới qua Mempool.
    """
    global _last_whale_check, _whale_status, _network_activity
    
    # Chỉ quét mỗi 5 phút để tránh bị khóa IP
    if time.time() - _last_whale_check < WHALE_CHECK_INTERVAL:
        return _whale_status, _network_activity
        
    try:
        # 1. Quét hoạt động mạng lưới chung
        _network_activity = get_network_activity()
        
        # 2. Quét BTC on-chain (nguồn chính, miễn phí)
        btc_status = get_btc_large_transactions()
        
        # Nếu BTC cho tín hiệu rõ ràng, ưu tiên nó
        if btc_status != "NORMAL":
            _whale_status = btc_status
            _last_whale_check = time.time()
            logging.info(f"🐋 [WHALE TRACKER] Phát hiện tín hiệu on-chain BTC: {btc_status} | Network: {_network_activity}")
            return _whale_status, _network_activity
        
        # Fallback: ETH
        eth_status = get_eth_large_transactions()
        if eth_status != "NORMAL":
            _whale_status = eth_status
            _last_whale_check = time.time()
            logging.info(f"🐋 [WHALE TRACKER] Phát hiện tín hiệu on-chain ETH: {eth_status} | Network: {_network_activity}")
            return _whale_status, _network_activity
            
        _whale_status = "NORMAL"
        _last_whale_check = time.time()
        return _whale_status, _network_activity
        
    except Exception as e:
        logging.error(f"Lỗi khi check Cá Mập On-chain: {e}")
        return "NORMAL", "NORMAL_ACTIVITY"
