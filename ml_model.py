import numpy as np
from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import logging
import ta
import pickle
import os
import threading

ml_lock = threading.Lock()

MODEL_PATH_PREFIX = "online_model"
SCALER_PATH = "online_scaler.pkl"

# Ensemble Models (Hội đồng AI - Deep Learning + Linear)
global_models = [
    SGDClassifier(loss='log_loss', penalty='l2', random_state=42),
    PassiveAggressiveClassifier(C=1.0, random_state=123),
    MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.01, max_iter=1, random_state=99, warm_start=True)
]
global_scaler = StandardScaler()
is_model_trained = False
_train_cycle_count = 0
_last_trained_timestamp = None  # Theo dõi nến cuối cùng đã train
MODEL_SAVE_INTERVAL = 30  # Chỉ lưu vào disk mỗi 30 lần train (~10 phút)

# Theo dõi độ quan trọng của Features
feature_importances = {}

# ===== ONLINE ACCURACY TRACKER =====
# Đo accuracy real-time: dự đoán vs thực tế

class OnlineAccuracyTracker:
    """
    Theo dõi accuracy của ML model theo thời gian thực.
    Lưu 10000 predictions gần nhất, so sánh với kết quả thực tế ở nến tiếp theo.
    Cảnh báo khi accuracy < 52% (đãnh bạc hoàn toàn).
    """
    def __init__(self, buffer_size=10000):
        self.predictions = []  # list of (predicted_class, timestamp)
        self.actuals = []      # list of actual_class
        self.buffer_size = buffer_size
        self.correct_count = 0
        self.total_count = 0
        self.pending_predictions = {}  # {timestamp: predicted_class}
        self._last_evaluated_timestamp = None
        
    def record_prediction(self, predicted_prob, current_candle_timestamp):
        """Được gọi SAU khi predict, LƯU lại dự đoán theo timestamp của nến hiện tại."""
        predicted_class = 1 if predicted_prob > 0.5 else 0
        # Liên tục cập nhật dự đoán cho nến hiện tại (lấy dự đoán cuối cùng sát giờ đóng nến nhất)
        self.pending_predictions[current_candle_timestamp] = predicted_class
        
        # Dọn dẹp memory rác nếu có
        if len(self.pending_predictions) > 10:
            oldest = min(self.pending_predictions.keys())
            del self.pending_predictions[oldest]
        
    def record_actual(self, actual_return, target_candle_timestamp, source_candle_timestamp):
        """Được gọi khi nến đã đóng, evaluate dự đoán của source_candle."""
        if source_candle_timestamp not in self.pending_predictions:
            return
            
        if self._last_evaluated_timestamp == target_candle_timestamp:
            return  # Đã evaluate nến này rồi
            
        self._last_evaluated_timestamp = target_candle_timestamp
        
        predicted_class = self.pending_predictions.pop(source_candle_timestamp)
        actual_class = 1 if actual_return > 0 else 0
        is_correct = (predicted_class == actual_class)
        
        self.total_count += 1
        if is_correct:
            self.correct_count += 1
            
        self.predictions.append(predicted_class)
        self.actuals.append(actual_class)
        
        # Giữ buffer không quá lớn
        if len(self.predictions) > self.buffer_size:
            # Trừ đi đúng/sai của phần tử bị loại bỏ
            old_pred = self.predictions.pop(0)
            old_actual = self.actuals.pop(0)
            if old_pred == old_actual:
                self.correct_count -= 1
            self.total_count -= 1
    
    def get_accuracy(self):
        """Accuracy trên N predictions gần nhất."""
        if self.total_count == 0:
            return 0.5  # Mặc định 50%
        return self.correct_count / self.total_count
    
    def is_performing_well(self, min_accuracy=0.52, min_samples=20):
        """Kiểm tra xem ML có đang làm việc tốt không."""
        if self.total_count < min_samples:
            return True  # Chưa đủ data để đánh giá
        return self.get_accuracy() >= min_accuracy

# Global accuracy trackers per symbol
accuracy_trackers = {}

def get_accuracy_tracker(symbol):
    if symbol not in accuracy_trackers:
        accuracy_trackers[symbol] = OnlineAccuracyTracker()
    return accuracy_trackers[symbol]

def load_model_from_disk():
    global global_models, global_scaler, is_model_trained
    try:
        if os.path.exists(SCALER_PATH):
            with open(SCALER_PATH, "rb") as f:
                global_scaler = pickle.load(f)
                
            all_loaded = True
            for i in range(len(global_models)):
                path = f"{MODEL_PATH_PREFIX}_{i}.pkl"
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        global_models[i] = pickle.load(f)
                else:
                    all_loaded = False
                    
            if all_loaded:
                is_model_trained = True
                logging.info("🧠 Đã nạp Hội Đồng AI (Ensemble ML) từ ổ cứng.")
    except Exception as e:
        logging.error(f"⚠️ Lỗi nạp não bộ AI: {e}")

def save_model_to_disk():
    try:
        if is_model_trained:
            with open(SCALER_PATH, "wb") as f:
                pickle.dump(global_scaler, f)
            for i, model in enumerate(global_models):
                path = f"{MODEL_PATH_PREFIX}_{i}.pkl"
                with open(path, "wb") as f:
                    pickle.dump(model, f)
    except Exception as e:
        logging.error(f"⚠️ Lỗi lưu não bộ AI: {e}")

load_model_from_disk()

def _prepare_features(df):
    df_ml = df.copy()
    df_ml['return'] = df_ml['close'].pct_change()
    df_ml['volatility'] = df_ml['high'] - df_ml['low']
    
    # TỐI ƯU HÓA CPU: Tái sử dụng các chỉ báo đã được tính từ strategy.py 
    # nếu có sẵn trong DataFrame, tránh việc thư viện 'ta' phải tính lại toàn bộ (tiết kiệm 50% CPU)
    if 'RSI' in df_ml:
        df_ml['rsi'] = df_ml['RSI']
    else:
        df_ml['rsi'] = ta.momentum.RSIIndicator(df_ml['close'], window=14).rsi()
        
    if 'MACD_line' in df_ml and 'MACD_signal' in df_ml:
        df_ml['macd'] = df_ml['MACD_line']
        df_ml['macd_signal'] = df_ml['MACD_signal']
    else:
        macd = ta.trend.MACD(df_ml['close'])
        df_ml['macd'] = macd.macd()
        df_ml['macd_signal'] = macd.macd_signal()
        
    if 'BB_upper' in df_ml and 'BB_lower' in df_ml:
        df_ml['bollinger_hband'] = df_ml['BB_upper']
        df_ml['bollinger_lband'] = df_ml['BB_lower']
    else:
        bb = ta.volatility.BollingerBands(df_ml['close'])
        df_ml['bollinger_hband'] = bb.bollinger_hband()
        df_ml['bollinger_lband'] = bb.bollinger_lband()
        
    if 'ATR' in df_ml:
        df_ml['atr'] = df_ml['ATR']
    else:
        df_ml['atr'] = ta.volatility.AverageTrueRange(df_ml['high'], df_ml['low'], df_ml['close']).average_true_range()
    
    features = ['return', 'volatility', 'rsi', 'macd', 'macd_signal', 'bollinger_hband', 'bollinger_lband', 'atr', 'volume']
    for feat in features:
        df_ml[f'{feat}_lag0'] = df_ml[feat]
        df_ml[f'{feat}_lag1'] = df_ml[feat].shift(1)
        
    df_ml['target'] = np.where(df_ml['return'].shift(-1) > 0, 1, 0)
    df_ml = df_ml.dropna()
    
    ml_features = [col for col in df_ml.columns if '_lag' in col]
    return df_ml[ml_features], df_ml['target'], ml_features

def track_feature_importance(feature_names, model):
    """Lưu lại trọng số tuyệt đối của các features để biết cái nào quan trọng nhất"""
    if hasattr(model, 'coef_'):
        coefs = np.abs(model.coef_[0])
        total = np.sum(coefs)
        if total > 0:
            for name, coef in zip(feature_names, coefs):
                importance = (coef / total) * 100
                if name in feature_importances:
                    # Đường trung bình động của độ quan trọng (EMA)
                    feature_importances[name] = feature_importances[name] * 0.9 + importance * 0.1
                else:
                    feature_importances[name] = importance

def train_online_model(df):
    with ml_lock:
        return _train_online_model_internal(df)

def _train_online_model_internal(df):
    """Tiến Hóa Toán Học (Online Machine Learning) với Ensemble Models"""
    global global_models, global_scaler, is_model_trained, _train_cycle_count, _last_trained_timestamp
    try:
        if len(df) < 50: return
        
        # Chỉ train 1 lần cho mỗi nến đóng (tránh overfit do train lặp đi lặp lại cùng 1 data)
        current_closed_time = df.iloc[-2]['timestamp']
        if _last_trained_timestamp == current_closed_time:
            return
        _last_trained_timestamp = current_closed_time
        
        X, y, feature_names = _prepare_features(df)
        
        # ALGO FIX: Loại bỏ 2 nến cuối cùng (nến chưa đóng và nến đích tương ứng của nó)
        # để đảm bảo mô hình chỉ học trên dữ liệu đã hoàn thành 100% (tránh Data Label Leakage)
        X_train = X.iloc[:-2]
        y_train = y.iloc[:-2]
        
        if not is_model_trained:
            X_scaled = global_scaler.fit_transform(X_train)
            for model in global_models:
                model.partial_fit(X_scaled, y_train, classes=np.array([0, 1]))
            is_model_trained = True
            save_model_to_disk()
        else:
            # FIX DRIFT: Cập nhật Scaler với dữ liệu mới để thích ứng với biến động thị trường (Concept Drift)
            global_scaler.partial_fit(X_train)
            X_scaled = global_scaler.transform(X_train)
            for model in global_models:
                model.partial_fit(X_scaled, y_train)
        
        # Theo dõi Feature Importance từ mô hình đầu tiên
        track_feature_importance(feature_names, global_models[0])
            
        _train_cycle_count += 1
        if _train_cycle_count % MODEL_SAVE_INTERVAL == 0:
            save_model_to_disk()
            
            # Log top 3 features quan trọng nhất
            if feature_importances:
                top_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:3]
                top_str = ", ".join([f"{k} ({v:.1f}%)" for k, v in top_features])
                logging.info(f"💾 [ML] Đã lưu Hội Đồng AI. Top Features: {top_str}")
        
    except Exception as e:
        logging.error(f"Lỗi Online Training: {e}")

def predict_next_candle(symbol, df):
    with ml_lock:
        return _predict_next_candle_internal(symbol, df)

def _predict_next_candle_internal(symbol, df):
    """Dự đoán nến tiếp theo với confidence score và accuracy tracking."""
    global global_models, global_scaler, is_model_trained
    tracker = get_accuracy_tracker(symbol)
    try:
        X, y, _ = _prepare_features(df)
        
        # ALGO FIX: Dùng nến gần nhất đã đóng hoàn toàn (N-2) thay vì nến đang mở (N-1)
        current_data = X.iloc[-2:-1]
        
        if not is_model_trained:
            train_online_model(df)
        
        # Cập nhật accuracy tracker: Kiểm chứng dự đoán lần trước với kết quả hiện tại
        if len(df) >= 3:
            # Nến vừa đóng xong là iloc[-2], nến trước đó là iloc[-3]
            # Dự đoán được đưa ra lúc iloc[-1] là iloc[-3] (source_candle)
            # Kết quả thực tế là return của iloc[-2] (target_candle)
            target_candle_timestamp = df.iloc[-2]['timestamp']
            source_candle_timestamp = df.iloc[-3]['timestamp']
            prev_return = (df.iloc[-2]['close'] - df.iloc[-3]['close']) / df.iloc[-3]['close']
            tracker.record_actual(prev_return, target_candle_timestamp, source_candle_timestamp)
            
        current_scaled = global_scaler.transform(current_data)
        
        # Hội đồng bỏ phiếu (Trung bình cộng xác suất của 3 mô hình)
        probs = []
        for model in global_models:
            if hasattr(model, 'predict_proba'):
                probs.append(model.predict_proba(current_scaled)[0][1])
            else:
                # Nếu mô hình không hỗ trợ predict_proba, dùng decision_function để xấp xỉ
                dec = model.decision_function(current_scaled)[0]
                prob = 1 / (1 + np.exp(-dec))
                probs.append(prob)
                
        # Ensemble Prediction
        avg_prob = float(np.mean(probs))
        
        # CONFIDENCE SCORE: Dựa trên sự đồng thuận của 3 models
        # std thấp = 3 models đồng ý = confidence cao
        # std cao = 3 models bất đồng = confidence thấp
        prob_std = float(np.std(probs))
        # Chuyển std thành confidence score (0-1): std=0 → conf=1, std=0.3 → conf=0.4
        confidence = max(0.0, 1.0 - (prob_std * 3.0))  # Scale factor 3x
        
        # Lưu prediction để kiểm chứng ở vòng lặp sau
        current_candle_timestamp = df.iloc[-1]['timestamp']
        tracker.record_prediction(avg_prob, current_candle_timestamp)
        
        # Cảnh báo nếu accuracy quá thấp
        current_accuracy = tracker.get_accuracy()
        if tracker.is_performing_well(min_accuracy=0.52) == False and tracker.total_count % 20 == 0:
            logging.warning(
                f"⚠️ [ML ACCURACY] Mô hình AI dự đoán kém: {current_accuracy:.1%} accuracy "
                f"trên {tracker.total_count} lần. Cân nhắc giảm trọng số ML."
            )
        
        return {
            'prob': avg_prob,
            'confidence': confidence,
            'accuracy': current_accuracy,
            'is_reliable': tracker.is_performing_well()
        }
        
    except Exception as e:
        logging.error(f"Lỗi AI ML Predict: {e}")
        return {
            'prob': 0.5,
            'confidence': 0.0,
            'accuracy': 0.5,
            'is_reliable': False
        }
