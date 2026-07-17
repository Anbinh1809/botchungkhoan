import os
import json
import logging
import subprocess
import sys
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from skynet import run_skynet_evolution

app = Flask(__name__)
CORS(app)

bot_process = None
arbitrage_process = None

def load_json(file_path):
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logging.warning(f"⚠️ Lỗi đọc file {file_path}: {e}")
            return {}
    return {}

def save_json(data, file_path):
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
    except (IOError, TypeError) as e:
        logging.error(f"⚠️ Lỗi lưu file {file_path}: {e}")

def init_settings():
    if not os.path.exists('settings.json'):
        save_json({"trade_spot": True, "trade_futures": True, "leverage": 10}, 'settings.json')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    is_running = bot_process is not None and bot_process.poll() is None
    is_arb_running = arbitrage_process is not None and arbitrage_process.poll() is None
    return jsonify({"running": is_running, "arbitrage_running": is_arb_running})

@app.route('/api/start', methods=['POST'])
def start_bot():
    global bot_process, arbitrage_process
    if bot_process is None or bot_process.poll() is not None:
        # Xoá log cũ trước khi chạy mới
        if os.path.exists('bot.log'):
            with open('bot.log', 'w') as f:
                pass  # Xóa nội dung file log
            
        bot_process = subprocess.Popen(
            [sys.executable, 'main.py'], 
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        
        # Bật luôn Arbitrage Bot song song
        if arbitrage_process is None or arbitrage_process.poll() is not None:
            arbitrage_process = subprocess.Popen(
                [sys.executable, 'arbitrage_bot.py'], 
                cwd=os.path.dirname(os.path.abspath(__file__))
            )
            
        return jsonify({"status": "success", "message": "Đã BẬT Siêu Bot và Máy in tiền Arbitrage!"})
    return jsonify({"status": "error", "message": "Bot is already running"})

@app.route('/api/stop', methods=['POST'])
def stop_bot():
    global bot_process, arbitrage_process
    if bot_process is not None and bot_process.poll() is None:
        bot_process.terminate()
        bot_process.wait()
        bot_process = None
        
    if arbitrage_process is not None and arbitrage_process.poll() is None:
        arbitrage_process.terminate()
        arbitrage_process.wait()
        arbitrage_process = None
        
    return jsonify({"status": "success", "message": "Đã TẮT toàn bộ hệ thống Bot!"})

@app.route('/api/settings', methods=['GET', 'POST'])
def manage_settings():
    if request.method == 'POST':
        data = request.json
        # MED-06 FIX: Validate leverage range trước khi lưu
        if 'leverage' in data:
            data['leverage'] = max(1, min(125, int(data.get('leverage', 10))))
        save_json(data, 'settings.json')
        return jsonify({"status": "success", "message": "\u0110ã lưu cài đặt"})
    
    settings = load_json('settings.json')
    if not settings:
        settings = {"trade_spot": True, "trade_futures": True, "leverage": 10}
    return jsonify(settings)

@app.route('/api/skynet/evolve', methods=['POST'])
def skynet_evolve():
    """Chạy Skynet evolution trong background thread để tránh block UI (BUG-06 FIX)."""
    import threading
    
    def run_in_background():
        try:
            result = run_skynet_evolution()
            logging.info(f"🧬 [SKYNET] Hoàn thành: {result.get('status')} — {result.get('message', '')}")
        except Exception as e:
            logging.error(f"❌ [SKYNET] Lỗi trong background thread: {e}")
    
    t = threading.Thread(target=run_in_background, daemon=True)
    t.start()
    
    return jsonify({
        "status": "processing",
        "message": "🧬 Skynet đang tiến hóa trong nền... Quá trình mất khoảng 1-2 phút. Kiểm tra Log để xem tiến trình."
    })

@app.route('/api/skynet/approve', methods=['POST'])
def skynet_approve():
    import shutil
    
    if os.path.exists('pending_strategy.py'):
        try:
            shutil.copy('pending_strategy.py', 'strategy.py')
            # Bot main loop will automatically detect strategy.py change and reload it
            os.remove('pending_strategy.py')
            logging.info("👍 Người dùng đã phê duyệt mã gen Skynet mới!")
            return jsonify({"status": "success", "message": "Đã ghi đè mã nguồn và tải lại chiến thuật thành công!"})
        except Exception as e:
            return jsonify({"status": "error", "message": f"Lỗi: {e}"})
    else:
        return jsonify({"status": "error", "message": "Không tìm thấy pending_strategy.py để duyệt."})

@app.route('/api/data')
def get_data():
    positions = load_json('positions.json')
    pnl = load_json('pnl.json')
    performance = load_json('performance_history.json')
    adaptive_params = load_json('adaptive_params.json')
    
    # MED-08 FIX: Dùng errors='replace' để tránh UnicodeDecodeError nếu log có ký tự lạ
    logs = []
    if os.path.exists('bot.log'):
        import collections
        with open('bot.log', 'r', encoding='utf-8', errors='replace') as f:
            lines = collections.deque(f, 200)
            logs = [line.strip() for line in lines if line.strip()]
            
    # Tính win rate từ performance history
    trades = performance.get('trades', [])
    win_rate = 0.0
    if trades:
        wins = sum(1 for t in trades if t.get('is_win', False))
        win_rate = round(wins / len(trades), 4)
            
    return jsonify({
        "positions": positions,
        "pnl": pnl,
        "logs": logs,
        "performance": {
            "total_trades": len(trades),
            "win_rate": win_rate,
            "adaptive_params": adaptive_params
        }
    })

if __name__ == '__main__':
    # Đảm bảo thư mục và file tồn tại
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    init_settings()
    app.run(host='127.0.0.1', port=5000, debug=False)
