---
name: botchungkhoan-patterns
description: Patterns và best practices cho dự án botchungkhoan. Dùng khi sửa lỗi hoặc nâng cấp bot giao dịch crypto.
---

# Bot Chứng Khoán — Patterns & Pitfalls

## Kiến trúc dự án

| File | Chức năng |
|------|-----------|
| `main.py` | Vòng lặp chính, quản lý positions (dict), đặt lệnh thật, trailing stop, DCA, cooldown |
| `agents.py` | 3 agent: AnalystAgent (phân tích), RiskManagerAgent (Q-Learning + risk sizing), ExecutionerAgent (TWAP) |
| `strategy.py` | Chiến lược kỹ thuật: RSI, MACD, ADX, ATR, VWAP, Volume Spike, Bollinger Bands |
| `ml_model.py` | Online ML (SGDClassifier partial_fit), features shift1/shift2 |
| `sentiment.py` | Gemini AI đọc tin tức + Fear/Greed Index (Alternative.me fallback) |
| `skynet.py` | Tự tiến hóa strategy bằng Gemini Pro (có backup + syntax check + multi-symbol test) |
| `whale_tracker.py` | Quét on-chain BTC (Blockchain.info API miễn phí) |
| `backtest.py` | Auto-optimization: grid search ATR_MULTIPLIER x RSI_THRESH |
| `evolution.py` | Genetic Algorithm engine (crossover + mutation) |
| `app.py` | Flask web dashboard (port 5000), điều khiển bot qua UI |
| `arbitrage_bot.py` | Funding rate arbitrage (Spot + Future hedge) |
| `config.py` | Đọc .env, cấu hình SYMBOLS, RISK, ATR, DCA |
| `memory.py` | Gemini rút bài học từ lệnh thua, lưu vào memory.json (max 50) |
| `adaptive_learning.py` | Adaptive Learning Engine: PerformanceTracker + AdaptiveParameterTuner + DecayingMemory |

## Position Dict Format

Lệnh đang giữ lưu trong `active_positions` dict:
- **Key format**: `{SYMBOL_BASE}_{MARKET}` ví dụ `BTC/USDT_SPOT`, `ETH/USDT_FUTURE`
- **Value fields**: `type`, `average_price`, `last_price`, `highest_price`/`lowest_price`, `sl_price`, `tp_price`, `total_amount_usdt`, `total_amount_coin`, `dca_steps`, `scaled_out`, `real_order`

> ⚠️ **CRITICAL**: Khi truy cập tp_price/sl_price trong phần quản lý position, luôn dùng `pos['tp_price']` chứ KHÔNG PHẢI biến local `tp_price` (biến đó chỉ tồn tại ở scope mở lệnh mới).

## Pitfalls Cần Nhớ

1. **Bare except TUYỆT ĐỐI CẤM**: Trong bot giao dịch thật, `except: pass` = mất tiền. Lệnh thất bại mà bot không biết → tưởng đã đóng nhưng chưa → mở thêm lệnh → cháy tài khoản.

2. **Gemini quota**: Mỗi lần gọi Gemini tốn tiền/token. Luôn cache kết quả:
   - Sentiment: cache 1 giờ
   - Chart analysis: chỉ gọi khi signal != HOLD
   - Không gọi trùng lặp (kiểm tra xem có 2 hàm làm cùng việc không)

3. **Skynet safety 4 lớp**:
   - Backup strategy.py trước khi tiến hóa
   - `compile()` check syntax code AI tạo ra
   - Test trên ≥3 symbol (không chỉ BTC) để tránh overfitting
   - Threshold tối thiểu 0.5% improvement
   - Auto-rollback nếu có exception

4. **Balance API**: Cache kết quả ≥60 giây. Không gọi mỗi vòng lặp (20s) → spam log + rate limit.

5. **ML model disk I/O**: Lưu model mỗi 30 cycles (~10 phút), không phải mỗi lần train.

6. **`google.generativeai` deprecated**: Package cũ, nên chuyển sang `google.genai` khi có thời gian.

7. **`predict_next_candle()` trả về dict**: Từ phiên bản Adaptive Learning, hàm này trả về `{'prob': float, 'confidence': float, 'accuracy': float, 'is_reliable': bool}` — KHÔNG PHẢI float thuần. Mọi caller phải dùng `result['prob']`.

8. **Dead code detection**: Luôn kiểm tra xem các hàm đã viết có được GỌI từ main loop không. Pattern thường gặp: viết method trong class nhưng quên gọi từ main.py. Ví dụ: `record_trade_result()`, `update_q_value()` từng bị "orphan" suốt thời gian dài.

9. **Symbol parsing từ pos_key**: pos_key format là `"BTC/USDT_SPOT"`. Dùng `rsplit('_', 1)` để tách (KHÔNG PHẢI `split('_')` vì `BTC/USDT` không chứa `_` nhưng `_SPOT`/`_FUTURE` thì có).

10. **Python indentation trong nested closure** (≥6 levels): Khi fix code sâu, `ast.parse()` KHÔNG phát hiện indentation bug — code vẫn SYNTAX OK nhưng logic hoàn toàn sai. PHẢI dùng AST walk để verify scope sau khi fix:
    ```python
    import ast
    tree = ast.parse(open('main.py', encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.context_expr, ast.Name) and item.context_expr.id == 'positions_lock':
                    for stmt in node.body:
                        if isinstance(stmt, ast.For):
                            print(f'For loop: lines {stmt.lineno}-{stmt.end_lineno}, body stmts: {len(stmt.body)}')
    ```
    Nếu for loop body chỉ có **1 stmt** (chỉ `if not startswith: continue`) → BUG! Phải có **≥5 stmts** bên trong.

11. **ML accuracy off-by-one candle**: Khi gọi `record_actual()` trong `_predict_next_candle_internal()`, dùng `df.iloc[-2] vs df.iloc[-3]` — KHÔNG PHẢI `iloc[-1] vs iloc[-2]`.
    - `iloc[-1]` = nến đang chạy (CHƯA đóng) → timing sai → accuracy bị invert thành ~9%
    - `iloc[-2]` = nến đã đóng gần nhất = kết quả thực tế của prediction vòng trước
    - Nếu accuracy ML < 20% hoặc > 80% một cách bất thường → nghi ngờ off-by-one, xóa model cũ, train lại.

12. **`return` vs `continue` trong for loop bên trong closure function**:
    ```python
    def process_symbol(symbol):
        with positions_lock:
            for pos_key, pos in list(active_positions.items()):
                if not pos_key.startswith(f"{symbol}_"): continue

                if not success:
                    continue  # ✅ Skip position này, xử lý position tiếp theo
                    # ❌ KHÔNG DÙNG: return  → thoát toàn bộ process_symbol()
    ```
    Exception: Dùng `return` khi muốn thoát hẳn function (ví dụ: cooldown check ở cuối function).

13. **3 bước validate bắt buộc sau khi fix indentation phức tạp**:
    1. `python -c "import ast; ast.parse(open('main.py', encoding='utf-8').read()); print('OK')"` — Syntax check cơ bản
    2. AST walk verify for loop body có đủ số statements (>1)
    3. Nếu code bị duplicate do replace tool không match đúng pattern, dùng Python script xóa trực tiếp:
       ```python
       with open('main.py', encoding='utf-8') as f: lines = f.readlines()
       del lines[start_idx:end_idx]  # 0-indexed
       with open('main.py', 'w', encoding='utf-8') as f: f.writelines(lines)
       ```


## Signal Pipeline (Thứ tự bộ lọc)

Tín hiệu phải qua ≥5 bộ lọc trước khi vào lệnh:

```
1. TA (MACD cross + RSI + ADX > 20)
2. VWAP filter (giá đúng phía so với VWAP)
3. Volume spike confirmation
4. Multi-timeframe (EMA20 vs EMA60)
5. Macro trend (SMA50 vs SMA200 — chặn ngược trend)
6. ML Confidence filter (bỏ qua ML nếu accuracy < 52%)
7. Gemini AI approval
8. RiskManager (whale tracking + Q-Learning + correlation + dynamic sizing + Monte Carlo)
```

## Risk Management Rules

- **Correlation groups**: BTC/ETH/BNB | SOL/ADA/XRP | DOGE/PEPE — max 2 lệnh cùng nhóm
- **Dynamic sizing**: Thua 2 lệnh → giảm 30%, thua 3 → giảm 50%, thắng 3 → tăng 20%
- **Cooldown**: 15 phút sau stoploss cho mỗi symbol
- **Smart trailing**: ATR-based (2x ATR) thay vì % cố định
- **Max same side**: Tối đa 2 lệnh LONG hoặc 2 lệnh SHORT cùng lúc
- **Max daily loss**: $50 → bot ngủ đông

## Adaptive Learning Integration

Bot tự điều chỉnh strategy params mỗi 5 phút dựa trên hiệu suất thực tế + regime:

- **AdaptiveParameterTuner**: Tự chỉnh ATR_SL, ATR_TP, RSI_thresh, risk_factor mỗi 5 phút
- **PerformanceTracker**: Tracking win_rate, avg_profit, max_drawdown, Sharpe ratio trên rolling 50 trades
- **OnlineAccuracyTracker**: Đo accuracy ML real-time, cảnh báo khi < 52%
- **Confidence Score**: std(3 ensemble models) → nếu bất đồng → giảm size

Khi đóng lệnh, PHẢI gọi 3 hàm theo thứ tự:
1. `risk_manager.record_trade_result(is_win)` — Dynamic risk sizing
2. `perf_tracker.record_trade(...)` — Performance tracking
3. `risk_manager.update_q_value(state_key, action, reward)` — Q-Learning update

14. **`global` declaration thiếu biến khi có assignment** (Phát hiện: sentiment.py — BUG-1):
    Python chỉ cần `global` khi bạn **GÁN** giá trị cho biến module-level bên trong function. Đọc thuần túy không cần, nhưng bất kỳ biến nào bị gán trong `except` block cũng phải được liệt kê trong `global`.
    ```python
    # ❌ WRONG — UnboundLocalError khi gặp assignment trong except block
    def my_func():
        global _cache_time, _cache_value  # THIẾU _cooldown_var
        ...
        except Exception:
            _cooldown_var = time.time() + 60  # → UnboundLocalError!

    # ✅ CORRECT
    def my_func():
        global _cache_time, _cache_value, _cooldown_var  # Đầy đủ
    ```
    **Quy tắc**: Grep toàn bộ function cho `= ` (assignment), rồi kiểm tra mỗi biến module-level có được liệt kê trong `global` statement không.

15. **Deadlock nested locks: `positions_lock → file_lock`** (Phát hiện: main.py — BUG-5):
    `save_positions()` được gọi bên trong `with positions_lock:` → `save_json()` → `with file_lock:`. Nếu thread khác giữ `file_lock` và chờ `positions_lock`, **DEADLOCK**.
    ```python
    # ❌ WRONG — positions_lock → file_lock (nguy hiểm nếu thread B giữ file_lock)
    with positions_lock:
        pos['highest_price'] = current_price
        save_positions(active_positions)  # ← acquire file_lock bên trong

    # ✅ CORRECT — Dùng hàm bypass file_lock khi đã có positions_lock
    def _save_positions_unlocked(positions):
        """Chỉ dùng khi đã đang giữ positions_lock."""
        try:
            with open(POSITIONS_FILE, 'w', encoding='utf-8') as f:
                json.dump(positions, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
        except Exception as e:
            logging.error(f"⚠️ Lỗi: {e}")

    with positions_lock:
        pos['highest_price'] = current_price
        _save_positions_unlocked(active_positions)  # ← không acquire thêm lock
    ```
    **Quy tắc**: Lock ordering phải nhất quán. Không bao giờ acquire lock B khi đang giữ lock A nếu có code khác làm ngược lại.

16. **`execute_twap_order` PHẢI có `reduce_only=True` khi đóng Futures** (Phát hiện: arbitrage_bot.py — BUG-3):
    Trên Binance Futures, nếu gọi `create_market_order` mà không có `reduceOnly: True`, lệnh có thể **MỞ THÊM POSITION MỚI** thay vì đóng position cũ → double position.
    ```python
    # ❌ WRONG — Có thể mở double position trên Binance Futures
    executioner.execute_twap_order(ex_future, symbol, 'buy', amount, 'future')

    # ✅ CORRECT — Chỉ đóng position, tuyệt đối không mở mới
    executioner.execute_twap_order(ex_future, symbol, 'buy', amount, 'future', reduce_only=True)
    ```
    **Quy tắc**: Tất cả lệnh **đóng** Futures (SL, TP, scale-out, arbitrage close) đều phải có `reduce_only=True`. Chỉ lệnh **mở** mới thì không cần.

17. **Variable name typo trong nested scope gây NameError muộn** (Phát hiện: ml_model.py — BUG-2):
    Hàm khai báo local var là `tracker` nhưng return dict dùng `accuracy_tracker` (tên module-level dict). Python không báo lỗi cho đến khi hàm được gọi thực sự.
    ```python
    # ❌ WRONG — accuracy_tracker là dict module-level, tracker là local var
    def predict(symbol, df):
        tracker = get_accuracy_tracker(symbol)  # local var
        ...
        return {'is_reliable': accuracy_tracker.is_performing_well()}  # ← NameError!

    # ✅ CORRECT
        return {'is_reliable': tracker.is_performing_well()}
    ```
    **Quy tắc**: Khi function return dict với nhiều keys, kiểm tra từng value reference — đặc biệt khi có biến tên tương tự ở module scope vs local scope. Đây là lỗi rất dễ bỏ qua vì syntax hoàn toàn hợp lệ.

18. **Data Race / RuntimeError khi mutate dict đa luồng** (Phát hiện: main.py — BUG-4):
    Bất kỳ thao tác GHI, XÓA (`del`), hoặc CẬP NHẬT phần tử nào trong `active_positions` ĐỀU PHẢI nằm bên trong khối `with positions_lock:`. Do dự án sử dụng `ThreadPoolExecutor` để xử lý nhiều symbol cùng lúc, nếu thay đổi dict bên ngoài Lock, hệ thống sẽ văng lỗi `RuntimeError: dictionary changed size during iteration`. Cực kỳ lưu ý khi thêm mới vị thế SPOT/FUTURES!

19. **UI Layout Shift trên Web Dashboard** (Phát hiện: app.py / index.html — UI/UX):
    Khi thiết kế Dashboard UI, nếu một nút bấm có chức năng Toggle (đổi chữ BẬT / TẮT), PHẢI set cứng chiều rộng (ví dụ `width: 220px;`) cho nút bấm đó thông qua class CSS, và KHÔNG để Javascript (`btn.className = ...`) ghi đè làm mất class cố định này. Nếu không, độ dài thay đổi sẽ khiến toàn bộ giao diện bên cạnh bị "giật" ngang.
20. **Tính Nhất Quán Giữa Chiến Thuật (TA) và AI (ML Gating)** (Kiến trúc Strategy):
    Tuyệt đối KHÔNG ĐƯỢC nhét các tín hiệu Counter-trend (Bắt đáy cản đỉnh, Mean Reversion) vào một con bot đang dùng mô hình Machine Learning được huấn luyện theo Trend (MACD/ADX).
    **Quy tắc**: Các tín hiệu phân tích kỹ thuật (TA) đưa ra phải cùng "hệ tư tưởng" với các feature mà ML đang học. Việc bắt bot Trend Following đi lướt sóng Sideway là TỰ SÁT. Thà chấp nhận bot "ngủ đông" không ra lệnh khi Sideway, còn hơn là vào lệnh rác để đốt tiền.

21. **Hệ Thống Cổng Lọc ML (ML Gating System)** (Bộ lọc nhiễu):
    Các chỉ báo phân tích kỹ thuật (TA) thường bị nhiễu và tạo ra tín hiệu giả (whipsaw).
    **Quy tắc**: Không bao giờ vào lệnh trực tiếp từ TA. TA chỉ đóng vai trò "Kích hoạt" (Trigger), sau đó phải đẩy tín hiệu qua Cổng ML (Machine Learning). Chỉ khi ML chấm điểm xác suất `prob > 0.55` (đối với BUY) hoặc `prob < 0.45` (đối với SELL) thì mới được phép khớp lệnh. Điều này chặn đứng các lệnh mù quáng.

22. **Xoay Vòng API Key (API Key Round-Robin)** (Chống Rate Limit):
    Gọi API miễn phí (như Groq AI) rất dễ bị quá tải (Rate Limit / Quota Exceeded).
    **Quy tắc**: Không bao giờ dùng cứng 1 API key. Trong `config.py`, hãy định nghĩa một mảng (list) chứa nhiều API Keys, và sử dụng thuật toán Round-Robin hoặc `random.choice` để luân chuyển key liên tục mỗi lần gọi request, giúp bot bất tử trước giới hạn API.

23. **Hiểm Họa Dọn Code Tự Động (Linting Fix Pitfall)** (An toàn Mã nguồn):
    Khi dùng tool tự động (như xóa `global` bị Flake8 báo lỗi F824), nó có thể xóa lầm các biến `global` đang được xài chung dòng.
    **Quy tắc**: Tuyệt đối không dùng Script thay thế chuỗi mù quáng (như `replace('global ', 'pass')`) để sửa lỗi Lint. Việc xóa `global` bừa bãi sẽ dẫn đến lỗi runtime nguy hiểm: `F823 local variable referenced before assignment`. Luôn phải Review bằng mắt người hoặc dùng công cụ AST Parsing.

## Skynet Security (Cập nhật)

`forbidden_words` trong `skynet.py` phải bao gồm **cả import nguy hiểm**:
```python
forbidden_words = ['os.', 'sys.', 'subprocess', 'eval(', 'exec(', 'open(', '__import__', 'requests.',
                   'import shutil', 'import socket', 'import paramiko', 'import ftplib',
                   'import smtplib', 'import urllib', 'import httplib']
```
Lý do: Nếu chỉ chặn `os.` mà không chặn `import os as o` → `o.system('rm -rf /')` vẫn chạy được.

## Hàm Helper An Toàn (Pattern cần dùng lại)

```python
def _save_positions_unlocked(positions):
    """BUG-5 FIX: Save positions mà KHÔNG acquire file_lock.
    CHỈ dùng khi đã đang giữ positions_lock để tránh deadlock nested locks."""
    try:
        with open(POSITIONS_FILE, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
    except Exception as e:
        logging.error(f"⚠️ Lỗi lưu positions (unlocked): {e}")
```

24. **Lỗi Tính Trung Bình Giá (Average Price) khi DCA trên FUTURES** (Lỗi chết người):
    Khi nhồi lệnh (Smart DCA) trên Futures, TUYỆT ĐỐI KHÔNG dùng công thức Tổng USDT / Tổng Coin để tính giá trung bình. Vì Tổng USDT ở đây là số tiền Margin ký quỹ, không phải Notional Value (Tổng giá trị thực). Việc chia như vậy sẽ khiến giá trung bình bị giảm xuống cực nhỏ (theo cấp số đòn bẩy) và bot tưởng nhầm đã lãi hàng ngàn phần trăm.
    
    `python
    # ❌ WRONG — Trên Futures, new_total_usdt là Margin!
    new_total_usdt = pos['total_amount_usdt'] + dca_amount_usdt
    new_avg_price = new_total_usdt / new_total_coin
    
    # ✅ CORRECT — Bắt buộc phải tính theo Notional Value (Giá trị hợp đồng thực tế)
    old_notional = pos['total_amount_coin'] * pos['average_price']
    new_notional = dca_amount_coin * current_price
    new_avg_price = (old_notional + new_notional) / new_total_coin
    `
    **Quy tắc**: Trong mọi logic liên quan đến Futures, luôn cẩn trọng phân biệt giữa **Margin USDT** và **Notional Value USDT**.

25. **Chống bão API Rate Limit (Thundering Herd / Burst Limit)** (Quản lý đa luồng):
    Khi dùng `ThreadPoolExecutor` để gửi nhiều request API qua các Key xoay vòng, nếu các luồng cùng dội vào API trong cùng 1 mili-giây, API sẽ đánh lỗi 429 vì Burst Limit (giới hạn request đồng thời). Nguy hiểm hơn, nếu gặp lỗi 429 mà vòng lặp `except` lập tức đổi Key và thử lại ngay (không có thời gian trễ), nó sẽ tạo ra cơn bão làm sập toàn bộ các Key còn lại trong vài giây.
    **Quy tắc**: 
    - Thêm **Jitter (độ trễ nhỏ)** khi nạp task vào Executor: `time.sleep(0.1)` giữa các lần `submit()` để tránh việc các luồng xuất phát cùng 1 lúc.
    - Thêm **Backoff (độ trễ lùi)** trong khối `except` của hàm gọi API: `time.sleep(1)` trước khi chuyển sang Key tiếp theo.
