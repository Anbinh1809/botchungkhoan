import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import logging
import ta
import pickle
import os
import threading
import warnings
import json
import tempfile
import time
import math

ml_lock = threading.RLock()

MODEL_PATH_PREFIX = "online_model"
SCALER_PATH = "online_scaler.pkl"
MODEL_BUNDLE_PATH = "online_model_bundle.pkl"
ML_HEALTH_FILE = "ml_health.json"
ML_HEALTH_WRITE_INTERVAL = 10

# Ensemble Models (Hội đồng AI - Deep Learning + Linear)
global_models = [
    SGDClassifier(loss='log_loss', penalty='l2', random_state=42),
    SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, random_state=123),
    MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.01, max_iter=1, random_state=99)
]
global_scaler = StandardScaler()
is_model_trained = False
_train_cycle_count = 0
_last_trained_timestamp = None  # Most recently trained source candle for dashboard display
_last_trained_timestamps = {}  # Per-symbol cursors for the shared cross-asset model
MODEL_SAVE_INTERVAL = 30  # Chỉ lưu vào disk mỗi 30 lần train (~10 phút)

# Theo dõi độ quan trọng của Features
feature_importances = {}
latest_predictions = {}
_last_health_write = 0.0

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

    def restore_summary(self, samples, accuracy, correct_predictions=None):
        """Restore the rolling accuracy state after a process restart.

        The model persists aggregate accuracy rather than raw candle data. A
        synthetic outcome buffer preserves the same aggregate score and lets
        normal rolling eviction continue without resetting the evidence to 0.
        """
        try:
            samples = max(0, min(self.buffer_size, int(samples)))
        except (TypeError, ValueError, OverflowError):
            samples = 0
        try:
            accuracy = min(1.0, max(0.0, float(accuracy)))
        except (TypeError, ValueError, OverflowError):
            accuracy = 0.5
        try:
            correct = int(correct_predictions)
        except (TypeError, ValueError, OverflowError):
            correct = round(samples * accuracy)
        correct = max(0, min(samples, correct))
        self.total_count = samples
        self.correct_count = correct
        self.predictions = [1] * samples
        self.actuals = [1] * correct + [0] * (samples - correct)
        self.pending_predictions = {}
        self._last_evaluated_timestamp = None

# Global accuracy trackers per symbol
accuracy_trackers = {}


def _load_persisted_accuracy_trackers():
    """Hydrate accuracy counters before the first health write overwrites them."""
    try:
        with open(ML_HEALTH_FILE, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not restore ML accuracy history: %s", exc)
        return

    symbols = payload.get("symbols", {}) if isinstance(payload, dict) else {}
    if not isinstance(symbols, dict):
        return
    restored = 0
    for symbol, snapshot in symbols.items():
        if not isinstance(snapshot, dict):
            continue
        try:
            samples = int(snapshot.get("samples", 0))
        except (TypeError, ValueError, OverflowError):
            continue
        if samples <= 0:
            continue
        tracker = OnlineAccuracyTracker()
        tracker.restore_summary(
            samples,
            snapshot.get("accuracy", 0.5),
            snapshot.get("correct_predictions"),
        )
        accuracy_trackers[str(symbol)] = tracker
        restored += 1
    if restored:
        logging.info("Restored ML accuracy history for %s symbols.", restored)


def get_accuracy_tracker(symbol):
    if symbol not in accuracy_trackers:
        accuracy_trackers[symbol] = OnlineAccuracyTracker()
    return accuracy_trackers[symbol]


def get_ml_health_snapshot(now=None):
    """Build a small, JSON-safe ML status payload for the local dashboard."""
    now = now or time.time()
    trackers = {}
    for symbol, tracker in accuracy_trackers.items():
        trackers[symbol] = {
            'accuracy': round(tracker.get_accuracy(), 6),
            'samples': tracker.total_count,
            'correct_predictions': tracker.correct_count,
            'evaluated': tracker.total_count >= 20,
            'reliable': tracker.is_performing_well(),
        }
    top_features = [
        {'name': name, 'importance': round(float(importance), 4)}
        for name, importance in sorted(feature_importances.items(), key=lambda item: item[1], reverse=True)[:8]
    ]
    return {
        'updated_at': now,
        'model_trained': is_model_trained,
        'last_trained_candle': str(_last_trained_timestamp) if _last_trained_timestamp is not None else None,
        'trained_symbols': len(_last_trained_timestamps),
        'symbols': trackers,
        'latest_predictions': latest_predictions.copy(),
        'top_features': top_features,
    }


_load_persisted_accuracy_trackers()


def _persist_ml_health(force=False):
    """Write at most once per interval so prediction work stays lightweight."""
    global _last_health_write
    now = time.time()
    if not force and now - _last_health_write < ML_HEALTH_WRITE_INTERVAL:
        return
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(ML_HEALTH_FILE)),
            prefix='.ml-health-',
            suffix='.json.tmp',
        )
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(get_ml_health_snapshot(now), handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, ML_HEALTH_FILE)
        _last_health_write = now
    except (OSError, TypeError, ValueError) as exc:
        logging.error(f"Could not persist ML health: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

def _atomic_pickle_dump(payload, path):
    """Persist one complete ML snapshot without exposing a half-written file."""
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(path)),
            prefix='.ml-model-',
            suffix='.pkl.tmp',
        )
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _load_legacy_model_bundle():
    """Read the old multi-file format into locals before changing live globals."""
    paths = [SCALER_PATH, *(f"{MODEL_PATH_PREFIX}_{i}.pkl" for i in range(len(global_models)))]
    if not all(os.path.exists(path) for path in paths):
        return None
    with open(SCALER_PATH, "rb") as handle:
        scaler = pickle.load(handle)
    models = []
    for index in range(len(global_models)):
        path = f"{MODEL_PATH_PREFIX}_{index}.pkl"
        with open(path, "rb") as handle:
            # A legacy ensemble may include an estimator that sklearn can still load
            # but labels deprecated.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                models.append(pickle.load(handle))
    return {"models": models, "scaler": scaler}


def _apply_loaded_model_bundle(bundle):
    global global_models, global_scaler, is_model_trained
    if not isinstance(bundle, dict):
        raise ValueError("ML bundle must be a dictionary")
    models = bundle.get("models")
    scaler = bundle.get("scaler")
    if not isinstance(models, list) or len(models) != len(global_models) or scaler is None:
        raise ValueError("ML bundle is incomplete")
    # ``partial_fit`` already retains learned weights.  Enabling ``warm_start``
    # on MLPClassifier makes recent sklearn releases reject a normal one-class
    # online batch after an earlier two-class batch.  Older saved bundles used
    # warm_start=True, so normalize them as they are loaded as well.
    for model in models:
        if isinstance(model, MLPClassifier):
            model.warm_start = False
    global_models = models
    global_scaler = scaler
    is_model_trained = True


def load_model_from_disk():
    try:
        if os.path.exists(MODEL_BUNDLE_PATH):
            with open(MODEL_BUNDLE_PATH, "rb") as handle:
                bundle = pickle.load(handle)
            _apply_loaded_model_bundle(bundle)
            logging.info("🧠 Đã nạp Hội Đồng AI (Ensemble ML) từ gói nguyên tử.")
            return

        legacy_bundle = _load_legacy_model_bundle()
        if legacy_bundle is not None:
            _apply_loaded_model_bundle(legacy_bundle)
            logging.info("🧠 Đã nạp Hội Đồng AI (Ensemble ML) từ định dạng cũ.")
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError) as exc:
        logging.warning("Could not load persisted ML model; retraining safely: %s", exc)
    except Exception as exc:
        logging.error(f"⚠️ Lỗi nạp não bộ AI: {exc}")


def save_model_to_disk():
    if not is_model_trained:
        return
    try:
        _atomic_pickle_dump(
            {
                "schema_version": 1,
                "saved_at": time.time(),
                "models": global_models,
                "scaler": global_scaler,
            },
            MODEL_BUNDLE_PATH,
        )
    except (OSError, pickle.PickleError, TypeError, ValueError) as exc:
        logging.error(f"⚠️ Lỗi lưu não bộ AI: {exc}")
    except Exception as exc:
        logging.error(f"⚠️ Lỗi lưu não bộ AI: {exc}")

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
        
    # Keep the current, still-forming candle out of the label set. ``np.where``
    # would turn its missing future return into a false 0 label, which quietly
    # teaches the model that every unfinished candle is bearish.
    future_return = df_ml['return'].shift(-1)
    df_ml['target'] = np.where(
        future_return.notna(),
        (future_return > 0).astype(int),
        np.nan,
    )
    df_ml = df_ml.replace([np.inf, -np.inf], np.nan).dropna()
    
    ml_features = [col for col in df_ml.columns if '_lag' in col]
    return df_ml[ml_features], df_ml['target'].astype(int), ml_features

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

def train_online_model(df, symbol=None):
    with ml_lock:
        return _train_online_model_internal(df, symbol)

def _train_online_model_internal(df, symbol=None):
    """Tiến Hóa Toán Học (Online Machine Learning) với Ensemble Models"""
    global global_models, global_scaler, is_model_trained, _train_cycle_count, _last_trained_timestamp
    try:
        if len(df) < 50: return

        X, y, feature_names = _prepare_features(df)
        
        # The final feature row is the most recently closed candle, whose target
        # is the still-forming candle. Reserve it for inference and train only on
        # fully closed source/target pairs.
        X_train = X.iloc[:-1]
        y_train = y.iloc[:-1]
        if len(X_train) < 2:
            return

        # The ensemble is intentionally shared across the configured assets, but
        # each asset needs its own cursor. A single global timestamp caused the
        # first worker to train while every other symbol silently skipped its
        # newly closed candle.
        training_key = str(symbol) if symbol is not None else '__global__'
        source_timestamps = df.loc[X_train.index, 'timestamp']
        last_source_timestamp = _last_trained_timestamps.get(training_key)
        if last_source_timestamp is not None:
            new_rows = source_timestamps > last_source_timestamp
            X_train = X_train.loc[new_rows]
            y_train = y_train.loc[new_rows]
            source_timestamps = source_timestamps.loc[new_rows]
        if X_train.empty:
            return
        
        if not is_model_trained:
            X_scaled = global_scaler.fit_transform(X_train)
            for model in global_models:
                if isinstance(model, MLPClassifier):
                    model.warm_start = False
                model.partial_fit(X_scaled, y_train, classes=np.array([0, 1]))
            is_model_trained = True
            save_model_to_disk()
        else:
            # FIX DRIFT: Cập nhật Scaler với dữ liệu mới để thích ứng với biến động thị trường (Concept Drift)
            global_scaler.partial_fit(X_train)
            X_scaled = global_scaler.transform(X_train)
            for model in global_models:
                if isinstance(model, MLPClassifier):
                    model.warm_start = False
                model.partial_fit(X_scaled, y_train)
        
        # Theo dõi Feature Importance từ mô hình đầu tiên
        track_feature_importance(feature_names, global_models[0])

        _last_trained_timestamps[training_key] = source_timestamps.iloc[-1]
        _last_trained_timestamp = source_timestamps.iloc[-1]
            
        _train_cycle_count += 1
        if _train_cycle_count % MODEL_SAVE_INTERVAL == 0:
            save_model_to_disk()
            
            # Log top 3 features quan trọng nhất
            if feature_importances:
                top_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:3]
                top_str = ", ".join([f"{k} ({v:.1f}%)" for k, v in top_features])
                logging.info(f"💾 [ML] Đã lưu Hội Đồng AI. Top Features: {top_str}")

        _persist_ml_health()
        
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
        
        if X.empty:
            raise ValueError("Not enough completed candles for an ML prediction")

        # ``_prepare_features`` removes the still-forming final candle, so the
        # final row now belongs to the most recently closed candle.
        current_data = X.iloc[-1:]
        
        if not is_model_trained:
            train_online_model(df, symbol=symbol)
        
        # Cập nhật accuracy tracker: Kiểm chứng dự đoán lần trước với kết quả hiện tại
        if len(df) >= 3:
            # The last closed candle is the result of the prediction recorded
            # from the candle immediately before it.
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
        if not probs or not all(math.isfinite(float(probability)) for probability in probs):
            raise ValueError("ML ensemble returned a non-finite probability")
        avg_prob = min(1.0, max(0.0, float(np.mean(probs))))
        
        # CONFIDENCE SCORE: Dựa trên sự đồng thuận của 3 models
        # std thấp = 3 models đồng ý = confidence cao
        # std cao = 3 models bất đồng = confidence thấp
        prob_std = float(np.std(probs))
        if not math.isfinite(prob_std):
            raise ValueError("ML ensemble returned a non-finite confidence")
        # Chuyển std thành confidence score (0-1): std=0 → conf=1, std=0.3 → conf=0.4
        confidence = max(0.0, 1.0 - (prob_std * 3.0))  # Scale factor 3x
        
        # Record the prediction against the closed source candle. On the next
        # candle it can be matched to the realized return without an off-by-one.
        source_candle_timestamp = df.iloc[-2]['timestamp']
        target_candle_timestamp = df.iloc[-1]['timestamp']
        tracker.record_prediction(avg_prob, source_candle_timestamp)
        
        # Cảnh báo nếu accuracy quá thấp
        current_accuracy = tracker.get_accuracy()
        if tracker.is_performing_well(min_accuracy=0.52) == False and tracker.total_count % 20 == 0:
            logging.warning(
                f"⚠️ [ML ACCURACY] Mô hình AI dự đoán kém: {current_accuracy:.1%} accuracy "
                f"trên {tracker.total_count} lần. Cân nhắc giảm trọng số ML."
            )
        
        result = {
            'prob': avg_prob,
            'confidence': confidence,
            'accuracy': current_accuracy,
            'is_reliable': tracker.is_performing_well()
        }
        latest_predictions[symbol] = {
            'prob': round(avg_prob, 6),
            'confidence': round(confidence, 6),
            'accuracy': round(current_accuracy, 6),
            'reliable': result['is_reliable'],
            'target_candle': str(target_candle_timestamp),
            'updated_at': time.time(),
        }
        _persist_ml_health()
        return result
        
    except Exception as e:
        logging.error(f"Lỗi AI ML Predict: {e}")
        return {
            'prob': 0.5,
            'confidence': 0.0,
            'accuracy': 0.5,
            'is_reliable': False
        }
