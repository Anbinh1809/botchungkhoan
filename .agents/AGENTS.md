# Workspace Rules — Bot Chứng Khoán

## Python Nested Indentation Safety Rule

Khi edit Python code có ≥5 levels of indentation (closures, with-blocks, nested loops):

**Bước 1**: Sau khi `replace_file_content` hoặc `multi_replace_file_content`, LUÔN chạy:
```
python -c "import ast; ast.parse(open('file.py', encoding='utf-8').read()); print('SYNTAX OK')"
```

**Bước 2**: `ast.parse()` KHÔNG phát hiện indentation bugs (code vẫn valid nhưng logic sai). Nếu fix liên quan đến `with lock:` hoặc for loop lồng nhau, dùng AST walk verify scope:
```python
import ast
tree = ast.parse(open('main.py', encoding='utf-8').read())
for node in ast.walk(tree):
    if isinstance(node, ast.For):
        print(f'For loop lines {node.lineno}-{node.end_lineno}, body stmts: {len(node.body)}')
```
For loop body phải có **>1 stmt** — nếu chỉ có 1 stmt thì indentation bị sai.

**Bước 3**: Nếu code bị duplicate sau replace, dùng Python script xóa trực tiếp:
```python
with open('file.py', encoding='utf-8') as f: lines = f.readlines()
del lines[start_idx:end_idx]  # 0-indexed
with open('file.py', 'w', encoding='utf-8') as f: f.writelines(lines)
```

---

## ML Accuracy Verification Rule

Khi thấy ML accuracy < 20% hoặc > 80% bất thường:
1. Kiểm tra timing của `record_actual()` — có bị off-by-one candle không?
2. Trong `predict_next_candle`, dùng `df.iloc[-2] vs df.iloc[-3]` (KHÔNG phải `iloc[-1] vs iloc[-2]`)
3. Xóa model cũ và train lại: xóa `online_model_*.pkl`, `online_scaler.pkl`

---

## `return` vs `continue` trong Closure

Trong `process_symbol(symbol)` closure được submit vào ThreadPoolExecutor:
- Dùng `continue` để skip position hiện tại, xử lý position tiếp
- Dùng `return` chỉ khi muốn thoát hẳn function (cooldown check, v.v.)
- KHÔNG dùng `return` trong for loop quản lý positions — sẽ bỏ qua SL/TP của các positions còn lại
