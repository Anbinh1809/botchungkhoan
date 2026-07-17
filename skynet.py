import os
import ast
import sys
import shutil
import time
import importlib
import logging
from config import GROQ_API_KEYS, get_next_groq_client, get_groq_keys_count
import pandas as pd
import ccxt


BACKUP_DIR = 'strategy_backups'


def evaluate_strategy_module(
        module_name, exchange, symbol='BTC/USDT', limit=2000):
    """
    Chạy thử (Backtest) một module chiến thuật để xem nó có lãi bao nhiêu %
    Tốc độ siêu nhanh (Vectorized Indicators).
    """
    try:
        strategy_mod = importlib.import_module(module_name)
        check_func = getattr(strategy_mod, 'check_buy_sell_signals')
        compute_func = getattr(strategy_mod, 'compute_indicators', None)

        bars = exchange.fetch_ohlcv(symbol, '5m', limit=limit)
        df = pd.DataFrame(
            bars,
            columns=[
                'timestamp',
                'open',
                'high',
                'low',
                'close',
                'volume'])

        # HIGH-SPEED BACKTEST: Tính toán toàn bộ Indicator 1 lần duy nhất
        if compute_func:
            df = compute_func(df)

        in_position = False
        position_type = None
        entry_price = 0
        profit_pct = 0

        # Mô phỏng nhanh (O(N))
        for i in range(35, len(df)-1):
            df_slice = df.iloc[:i + 1]
            
            # Truyền compute_inds=False để không tính lại từ đầu
            if compute_func:
                res = check_func(df_slice, compute_inds=False)
            else:
                res = check_func(df_slice)

            if not in_position:
                if res['signal'] == 'BUY':
                    in_position = True
                    position_type = 'LONG'
                    entry_price = df.iloc[i+1]['open']
                elif res['signal'] == 'SELL':
                    in_position = True
                    position_type = 'SHORT'
                    entry_price = df.iloc[i+1]['open']
            else:
                high_price = df.iloc[i+1]['high']
                low_price = df.iloc[i+1]['low']
                
                if position_type == 'LONG':
                    sl_price = entry_price * 0.98  # 2% SL
                    tp_price = entry_price * 1.04  # 4% TP
                    
                    if low_price <= sl_price:
                        profit_pct += (sl_price - entry_price) / entry_price
                        in_position = False
                    elif high_price >= tp_price:
                        profit_pct += (tp_price - entry_price) / entry_price
                        in_position = False
                    elif res['signal'] == 'SELL':
                        curr_price = df.iloc[i+1]['open']
                        profit_pct += (curr_price - entry_price) / entry_price
                        in_position = False
                        
                elif position_type == 'SHORT':
                    sl_price = entry_price * 1.02  # 2% SL
                    tp_price = entry_price * 0.96  # 4% TP
                    
                    if high_price >= sl_price:
                        profit_pct += (entry_price - sl_price) / entry_price
                        in_position = False
                    elif low_price <= tp_price:
                        profit_pct += (entry_price - tp_price) / entry_price
                        in_position = False
                    elif res['signal'] == 'BUY':
                        curr_price = df.iloc[i+1]['open']
                        profit_pct += (entry_price - curr_price) / entry_price
                        in_position = False

        return profit_pct
    except Exception as e:
        logging.error(f"Lỗi khi đánh giá {module_name}: {e}")
        return -999.0


def validate_python_code(code_string):
    """
    SAFETY CHECK: Kiểm tra code Python có hợp lệ syntax không và chặn mã độc hại bằng AST.
    """
    try:
        tree = ast.parse(code_string)
    except SyntaxError as e:
        return False, f"Syntax Error dòng {e.lineno}: {e.msg}"
        
    class SecurityVisitor(ast.NodeVisitor):
        def __init__(self):
            self.errors = []
            self.blocked_funcs = {'eval', 'exec', 'open', '__import__', 'globals', 'locals', 'getattr', 'setattr', 'delattr', 'hasattr'}
            
        def visit_Import(self, node):
            self.errors.append("Bảo mật: Không được phép import module mới.")
            self.generic_visit(node)
            
        def visit_ImportFrom(self, node):
            self.errors.append("Bảo mật: Không được phép from ... import.")
            self.generic_visit(node)
            
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id in self.blocked_funcs:
                self.errors.append(f"Bảo mật: Gọi hàm cấm '{node.func.id}'.")
            self.generic_visit(node)
            
        def visit_Attribute(self, node):
            if node.attr.startswith('__'):
                self.errors.append(f"Bảo mật: Truy cập thuộc tính hệ thống '{node.attr}'.")
            self.generic_visit(node)

    visitor = SecurityVisitor()
    visitor.visit(tree)
    
    if visitor.errors:
        return False, visitor.errors[0]
        
    return True, "Syntax OK"


def run_skynet_evolution():
    logging.info(
        "🤖 TỈNH GIẤC SKYNET: Đang tiến hành phân tích và viết lại mã nguồn...")

    if not GROQ_API_KEYS:
        return {"status": "error", "message": "Thiếu GROQ_API_KEYS trong config."}

    backup_path = None  # Khai báo trước để tránh NameError trong except block
    try:
        with open('strategy.py', 'r', encoding='utf-8') as f:
            old_code = f.read()

        # SAFETY: Backup strategy.py trước khi làm bất cứ điều gì
        os.makedirs(BACKUP_DIR, exist_ok=True)
        backup_name = f"strategy_backup_{int(time.time())}.py"
        backup_path = os.path.join(BACKUP_DIR, backup_name)
        shutil.copy('strategy.py', backup_path)
        logging.info(f"💾 Đã backup strategy.py → {backup_path}")
        
        # MED-05 FIX: Xóa backup cũ hơn 7 ngày để tránh disk đầy
        try:
            cutoff = time.time() - 7 * 24 * 3600  # 7 ngày
            for fname in os.listdir(BACKUP_DIR):
                fpath = os.path.join(BACKUP_DIR, fname)
                if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                    os.remove(fpath)
                    logging.debug(f"🗑️ [SKYNET] Xóa backup cũ: {fname}")
        except Exception as cleanup_err:
            logging.warning(f"⚠️ [SKYNET] Không thể dọn backup cũ: {cleanup_err}")

        prompt = f"""
        You are a highly advanced Quantitative Trading AI.
        Below is the current Python source code for my trading strategy (strategy.py).
        It uses pandas, numpy, and the 'ta' library.

        ```python
        {old_code}
        ```

        Your task: Rewrite the `check_buy_sell_signals(df)` function to be more profitable.
        You can use combinations of RSI, MACD, Bollinger Bands, Stochastics, VWAP, or anything else from the 'ta' library.
        IMPORTANT:
        - Return the ENTIRE updated Python code. Do not omit existing functions like `check_macro_trend`, `check_whale_walls`, `calculate_vwap`, `detect_volume_spike`.
        - Keep the same function signatures and return formats.
        - The function must return a dict with at least 'signal' and 'atr' keys.
        Wrap your entire code in ```python ... ``` blocks.
        """

        max_retries = get_groq_keys_count()
        response = None
        api_err = None
        for attempt in range(max_retries):
            client, model_name = get_next_groq_client()
            if not client:
                break
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                break # Thành công thì thoát vòng lặp
            except Exception as e:
                api_err = e
                error_str = str(e)
                if "429" in error_str or "Rate limit" in error_str:
                    logging.warning(f"⚠️ Groq Key bị Rate Limit (429) khi Skynet tiến hóa. Đổi Key... (Lần {attempt+1}/{max_retries})")
                    from config import set_groq_client_cooldown
                    set_groq_client_cooldown(client, 60)
                    import time
                    time.sleep(1) # Backoff
                else:
                    logging.error(f"Lỗi gọi Groq API (Skynet): {e}")
                    break
        
        if not response:
            return {"status": "error", "message": f"API Error / Rate Limit: {api_err}"}
            
        # Bóc tách code Python từ phản hồi
        raw_text = response.choices[0].message.content
        if '```python' in raw_text:
            new_code = raw_text.split('```python')[1].split('```')[0].strip()
        elif '```' in raw_text:
            new_code = raw_text.split('```')[1].strip()
        else:
            return {"status": "error", 
                "message": "Groq không trả về mã Python hợp lệ."}

        # SAFETY CHECK 1: Kiểm tra syntax trước khi deploy
        is_valid, syntax_msg = validate_python_code(new_code)
        if not is_valid:
            logging.error(f"❌ Code AI viết bị lỗi syntax: {syntax_msg}")
            return {"status": "error",
                    "message": f"Code AI bị lỗi syntax: {syntax_msg}"}

        # SAFETY CHECK 2: Kiểm tra code có chứa hàm bắt buộc không
        required_functions = [
            'check_buy_sell_signals',
            'check_macro_trend',
            'check_whale_walls']
        for func_name in required_functions:
            if f"def {func_name}" not in new_code:
                logging.error(f"❌ Code AI thiếu hàm bắt buộc: {func_name}")
                return {
                    "status": "error", "message": f"Code AI thiếu hàm: {func_name}. Hủy bỏ đột biến."}

        # Lưu vào vùng cách ly (Sandbox)
        with open('temp_strategy.py', 'w', encoding='utf-8') as f:
            f.write(new_code)

        logging.info(
            "Vùng Cách Ly: Bắt đầu cho thuật toán AI mới thi đấu với thuật toán Cũ...")

        # Chạy giả lập so sánh trên NHIỀU SYMBOL (không chỉ BTC)
        ex = ccxt.binance()
        test_symbols = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']

        # HIGH-02 FIX: Xóa cache cả 2 module trước khi evaluate để đảm bảo dùng code mới
        for mod_name in ['strategy', 'temp_strategy']:
            if mod_name in sys.modules:
                del sys.modules[mod_name]  # Bộ nhớ cache sẽ bị xóa, import lại sẽ nạp file mới

        total_old_profit = 0
        total_new_profit = 0

        for test_sym in test_symbols:
            try:
                old_p = evaluate_strategy_module(
                    'strategy', ex, symbol=test_sym)
                new_p = evaluate_strategy_module(
                    'temp_strategy', ex, symbol=test_sym)
                total_old_profit += old_p
                total_new_profit += new_p
                logging.info(
                    f"  📊 {test_sym}: Cũ {old_p*100:.2f}% vs Mới {new_p*100:.2f}%")
            except Exception as e:
                logging.warning(f"  ⚠️ Bỏ qua {test_sym}: {e}")

        avg_old = total_old_profit / len(test_symbols)
        avg_new = total_new_profit / len(test_symbols)

        logging.info(
            f"Kết quả tổng kết: TB Cũ ({avg_old*100:.2f}%) vs TB Mới ({avg_new*100:.2f}%)")

        # SAFETY CHECK 3: Yêu cầu lãi hơn ít nhất 0.5% để tránh overfitting
        MIN_IMPROVEMENT = 0.005  # 0.5%

        if avg_new > avg_old + MIN_IMPROVEMENT:
            logging.info(
                "🎉 THUẬT TOÁN MỚI ƯU VIỆT HƠN! Đã lưu vào pending_strategy.py. Đang chờ người dùng phê duyệt...")
            shutil.copy('temp_strategy.py', 'pending_strategy.py')
            
            # Dọn dẹp sandbox file
            if os.path.exists('temp_strategy.py'):
                os.remove('temp_strategy.py')

            return {
                "status": "pending_approval",
                "message": f"Tiến hóa thành công! TB lãi mới {avg_new*100:.2f}% (Cũ: {avg_old*100:.2f}%). Vui lòng gọi API /api/skynet/approve để duyệt.",
                "new_profit": avg_new
            }
        else:
            logging.info(
                f"❌ Thuật toán mới chưa đủ tốt (cần hơn {MIN_IMPROVEMENT*100}%). Giữ lại code cũ.")
            # Dọn dẹp sandbox file
            if os.path.exists('temp_strategy.py'):
                os.remove('temp_strategy.py')
            return {
                "status": "rejected",
                "message": f"AI viết code chưa đủ tốt (TB {avg_new*100:.2f}% vs Cũ {avg_old*100:.2f}%). Cần hơn {MIN_IMPROVEMENT*100}% để được chấp nhận."
            }

    except Exception as e:
        msg = f"Lỗi trong quá trình tiến hóa: {e}"
        logging.error(msg)

        # SAFETY: Nếu lỗi, khôi phục backup
        if backup_path and os.path.exists(backup_path):
            logging.info(f"🔄 Khôi phục backup: {backup_path}")
            shutil.copy(backup_path, 'strategy.py')

        return {"status": "error", "message": msg}


if __name__ == "__main__":
    run_skynet_evolution()
