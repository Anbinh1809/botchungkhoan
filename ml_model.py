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
from regime import get_market_regime_snapshot

ml_lock = threading.RLock()

MODEL_PATH_PREFIX = "online_model"
SCALER_PATH = "online_scaler.pkl"
MODEL_BUNDLE_PATH = "online_model_bundle.pkl"
ML_HEALTH_FILE = "ml_health.json"
ML_HEALTH_WRITE_INTERVAL = 10
MODEL_SCHEMA_VERSION = 4
ML_LABEL_HORIZON = 3
ML_ROUND_TRIP_COST_PCT = 0.004
ML_RELIABILITY_MIN_SAMPLES = 50
ML_REGIME_RELIABILITY_MIN_SAMPLES = 12
ML_RELIABILITY_MIN_ACCURACY = 0.54
ML_RELIABILITY_MAX_BRIER = 0.24
ML_ACCURACY_BUFFER_SIZE = 2_000
ML_PERSISTED_HISTORY_LIMIT = ML_ACCURACY_BUFFER_SIZE


def _finite_probability(value, default=0.5):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default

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
    def __init__(self, buffer_size=ML_ACCURACY_BUFFER_SIZE):
        self.predictions = []  # list of (predicted_class, timestamp)
        self.actuals = []      # list of actual_class
        self.probabilities = []
        self.regimes = []
        self.buffer_size = buffer_size
        self.correct_count = 0
        self.total_count = 0
        self.positive_count = 0
        self.regime_stats = {}
        self.pending_predictions = {}  # {timestamp: predicted_class}
        self.pending_probabilities = {}
        self.pending_regimes = {}
        self.pending_target_timestamps = {}
        self._last_evaluated_timestamp = None
        self._brier_sum = 0.0
        self._log_loss_sum = 0.0
        
    def record_prediction(self, predicted_prob, current_candle_timestamp, target_candle_timestamp=None, regime='UNKNOWN'):
        """Được gọi SAU khi predict, LƯU lại dự đoán theo timestamp của nến hiện tại."""
        predicted_class = 1 if predicted_prob > 0.5 else 0
        # Liên tục cập nhật dự đoán cho nến hiện tại (lấy dự đoán cuối cùng sát giờ đóng nến nhất)
        self.pending_predictions[current_candle_timestamp] = predicted_class
        self.pending_probabilities[current_candle_timestamp] = min(
            1.0, max(0.0, _finite_probability(predicted_prob))
        )
        self.pending_regimes[current_candle_timestamp] = str(regime or 'UNKNOWN').upper()
        if target_candle_timestamp is not None:
            self.pending_target_timestamps[current_candle_timestamp] = target_candle_timestamp
        
        # Dọn dẹp memory rác nếu có
        if len(self.pending_predictions) > 10:
            oldest = min(self.pending_predictions.keys())
            del self.pending_predictions[oldest]
            self.pending_probabilities.pop(oldest, None)
            self.pending_regimes.pop(oldest, None)
            self.pending_target_timestamps.pop(oldest, None)
        
    def record_actual(self, actual_return, target_candle_timestamp, source_candle_timestamp):
        """Được gọi khi nến đã đóng, evaluate dự đoán của source_candle."""
        if source_candle_timestamp not in self.pending_predictions:
            return
            
        if self._last_evaluated_timestamp == target_candle_timestamp:
            return  # Đã evaluate nến này rồi
            
        self._last_evaluated_timestamp = target_candle_timestamp
        
        predicted_class = self.pending_predictions.pop(source_candle_timestamp)
        predicted_prob = self.pending_probabilities.pop(
            source_candle_timestamp, float(predicted_class)
        )
        regime = self.pending_regimes.pop(source_candle_timestamp, 'UNKNOWN')
        self.pending_target_timestamps.pop(source_candle_timestamp, None)
        if actual_return > ML_ROUND_TRIP_COST_PCT:
            actual_class = 1
        elif actual_return < -ML_ROUND_TRIP_COST_PCT:
            actual_class = 0
        else:
            # Flat outcomes are neither a directional win nor a directional
            # loss for this binary model. Do not contaminate accuracy.
            self.pending_predictions.pop(source_candle_timestamp, None)
            self.pending_probabilities.pop(source_candle_timestamp, None)
            self.pending_regimes.pop(source_candle_timestamp, None)
            self.pending_target_timestamps.pop(source_candle_timestamp, None)
            return False
        is_correct = (predicted_class == actual_class)
        
        self.total_count += 1
        self.positive_count += actual_class
        if is_correct:
            self.correct_count += 1
            
        self.predictions.append(predicted_class)
        self.actuals.append(actual_class)
        self.probabilities.append(predicted_prob)
        self.regimes.append(regime)
        clipped_probability = min(1.0 - 1e-6, max(1e-6, predicted_prob))
        self._brier_sum += (predicted_prob - actual_class) ** 2
        self._log_loss_sum += -(
            actual_class * math.log(clipped_probability)
            + (1 - actual_class) * math.log(1.0 - clipped_probability)
        )
        bucket = self.regime_stats.setdefault(
            regime,
            {'samples': 0, 'positive_count': 0, 'correct_predictions': 0, 'brier_sum': 0.0},
        )
        bucket['samples'] += 1
        bucket['positive_count'] += actual_class
        bucket['correct_predictions'] += int(is_correct)
        bucket['brier_sum'] += (predicted_prob - actual_class) ** 2
        
        # Giữ buffer không quá lớn
        if len(self.predictions) > self.buffer_size:
            # Trừ đi đúng/sai của phần tử bị loại bỏ
            old_pred = self.predictions.pop(0)
            old_actual = self.actuals.pop(0)
            old_probability = self.probabilities.pop(0)
            old_regime = self.regimes.pop(0)
            self.positive_count -= old_actual
            if old_pred == old_actual:
                self.correct_count -= 1
            self._brier_sum -= (old_probability - old_actual) ** 2
            old_clipped_probability = min(1.0 - 1e-6, max(1e-6, old_probability))
            self._log_loss_sum -= -(
                old_actual * math.log(old_clipped_probability)
                + (1 - old_actual) * math.log(1.0 - old_clipped_probability)
            )
            self.total_count -= 1
            old_bucket = self.regime_stats.get(old_regime)
            if old_bucket:
                old_bucket['samples'] -= 1
                old_bucket['positive_count'] -= old_actual
                old_bucket['correct_predictions'] -= int(old_pred == old_actual)
                old_bucket['brier_sum'] -= (old_probability - old_actual) ** 2
                if old_bucket['samples'] <= 0:
                    self.regime_stats.pop(old_regime, None)
    
    def get_accuracy(self):
        """Accuracy trên N predictions gần nhất."""
        if self.total_count == 0:
            return 0.5  # Mặc định 50%
        return self.correct_count / self.total_count

    def get_brier_score(self):
        """Mean squared probability error; lower is better."""
        if self.total_count <= 0:
            return 0.25
        return float(max(0.0, self._brier_sum) / self.total_count)

    def get_log_loss(self):
        """Binary cross entropy for probability calibration monitoring."""
        if self.total_count <= 0:
            return math.log(2.0)
        return float(max(0.0, self._log_loss_sum) / self.total_count)

    def get_regime_stats(self):
        """Return compact performance evidence split by market regime."""
        result = {}
        for regime, bucket in self.regime_stats.items():
            samples = max(0, int(bucket.get('samples', 0)))
            if samples <= 0:
                continue
            result[regime] = {
                'samples': samples,
                'positive_rate': round(bucket.get('positive_count', 0) / samples, 6),
                'accuracy': round(bucket.get('correct_predictions', 0) / samples, 6),
                'brier_score': round(max(0.0, bucket.get('brier_sum', 0.0)) / samples, 6),
                'reliable': (
                    samples >= ML_REGIME_RELIABILITY_MIN_SAMPLES
                    and bucket.get('correct_predictions', 0) / samples >= 0.52
                    and max(0.0, bucket.get('brier_sum', 0.0)) / samples <= 0.26
                ),
            }
        return result

    def calibrate_probability(self, raw_probability, regime='UNKNOWN'):
        """Shrink untested probabilities toward evidence-backed priors.

        A fresh model is deliberately prevented from being overconfident. As
        closed-candle evidence accumulates, the symbol/regime outcome rate
        contributes more to the probability used by the entry gate.
        """
        raw = min(1.0, max(0.0, _finite_probability(raw_probability)))
        total = max(0, self.total_count)
        global_prior = (
            (self.positive_count + 5.0) / (total + 10.0)
            if total else 0.5
        )
        key = str(regime or 'UNKNOWN').upper()
        bucket = self.regime_stats.get(key, {})
        regime_samples = max(0, int(bucket.get('samples', 0)))
        regime_prior = (
            (bucket.get('positive_count', 0) + 3.0) / (regime_samples + 6.0)
            if regime_samples else global_prior
        )
        raw_strength = max(0.35, min(1.0, total / 40.0))
        model_probability = 0.5 + (raw - 0.5) * raw_strength
        prior_weight = min(0.60, regime_samples / 50.0 * 0.60)
        calibrated = model_probability * (1.0 - prior_weight) + regime_prior * prior_weight
        return min(1.0, max(0.0, calibrated))

    def regime_reliability(
        self, regime='UNKNOWN', min_samples=ML_REGIME_RELIABILITY_MIN_SAMPLES
    ):
        bucket = self.get_regime_stats().get(str(regime or 'UNKNOWN').upper())
        if not bucket or bucket['samples'] < min_samples:
            # Missing regime evidence must never be reported as reliable.  The
            # overall ML gate already fails closed, and this keeps diagnostics
            # and future callers consistent with that policy.
            return False, 0
        return bool(bucket['reliable']), bucket['samples']
    
    def is_performing_well(
        self,
        min_accuracy=ML_RELIABILITY_MIN_ACCURACY,
        min_samples=ML_RELIABILITY_MIN_SAMPLES,
    ):
        """Kiểm tra xem ML có đang làm việc tốt không."""
        if self.total_count < min_samples:
            return False  # Chưa đủ data để đánh giá an toàn
        return self.get_accuracy() >= min_accuracy and self.get_brier_score() <= ML_RELIABILITY_MAX_BRIER

    def export_history(self, limit=ML_PERSISTED_HISTORY_LIMIT):
        """Return a bounded, JSON-safe sample window for exact restarts."""
        try:
            limit = max(0, min(self.buffer_size, int(limit)))
        except (TypeError, ValueError, OverflowError):
            limit = self.buffer_size
        size = min(
            len(self.predictions),
            len(self.actuals),
            len(self.probabilities),
            len(self.regimes),
        )
        start = max(0, size - limit)
        return [
            {
                "predicted_class": int(self.predictions[index]),
                "actual_class": int(self.actuals[index]),
                "probability": round(float(self.probabilities[index]), 8),
                "regime": str(self.regimes[index] or "UNKNOWN")[:40],
            }
            for index in range(start, size)
        ]

    def restore_summary(
        self,
        samples,
        accuracy,
        correct_predictions=None,
        positive_count=None,
        regime_stats=None,
        history=None,
        brier_score=None,
        log_loss=None,
    ):
        """Restore exact rolling evidence when a bounded history is present.

        Older health files only contain aggregates, so a conservative
        compatibility fallback remains. New health files persist the bounded
        rows and therefore preserve Brier/log-loss without synthetic samples.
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
        restored_rows = []
        if isinstance(history, list):
            for item in history[-self.buffer_size:]:
                if not isinstance(item, dict):
                    continue
                try:
                    predicted_class = int(item.get("predicted_class"))
                    actual_class = int(item.get("actual_class"))
                    probability = float(item.get("probability"))
                except (TypeError, ValueError, OverflowError):
                    continue
                if predicted_class not in {0, 1} or actual_class not in {0, 1}:
                    continue
                if not math.isfinite(probability):
                    continue
                restored_rows.append(
                    (
                        predicted_class,
                        actual_class,
                        min(1.0, max(0.0, probability)),
                        str(item.get("regime") or "UNKNOWN").upper()[:40],
                    )
                )

        if restored_rows:
            self.predictions = [row[0] for row in restored_rows]
            self.actuals = [row[1] for row in restored_rows]
            self.probabilities = [row[2] for row in restored_rows]
            self.regimes = [row[3] for row in restored_rows]
            self.total_count = len(restored_rows)
            self.correct_count = sum(
                int(predicted == actual)
                for predicted, actual in zip(self.predictions, self.actuals)
            )
            self.positive_count = sum(self.actuals)
            self._brier_sum = sum(
                (probability - actual) ** 2
                for probability, actual in zip(self.probabilities, self.actuals)
            )
            self._log_loss_sum = sum(
                -(
                    actual * math.log(min(1.0 - 1e-6, max(1e-6, probability)))
                    + (1 - actual)
                    * math.log(1.0 - min(1.0 - 1e-6, max(1e-6, probability)))
                )
                for probability, actual in zip(self.probabilities, self.actuals)
            )
        else:
            self.total_count = samples
            self.correct_count = correct
            try:
                self.positive_count = max(0, min(samples, int(positive_count)))
            except (TypeError, ValueError, OverflowError):
                self.positive_count = correct
            self.predictions = [1] * samples
            self.actuals = [1] * correct + [0] * (samples - correct)
            self.probabilities = [0.55] * samples
            self.regimes = ['UNKNOWN'] * samples
            fallback_brier = _finite_probability(brier_score, 0.25)
            fallback_log_loss = _finite_probability(log_loss, math.log(2.0))
            self._brier_sum = max(0.0, fallback_brier) * samples
            self._log_loss_sum = max(0.0, fallback_log_loss) * samples
        self.regime_stats = {}
        if restored_rows:
            for regime, predicted, actual, probability in zip(
                self.regimes, self.predictions, self.actuals, self.probabilities
            ):
                bucket = self.regime_stats.setdefault(
                    regime,
                    {
                        'samples': 0,
                        'positive_count': 0,
                        'correct_predictions': 0,
                        'brier_sum': 0.0,
                    },
                )
                bucket['samples'] += 1
                bucket['positive_count'] += actual
                bucket['correct_predictions'] += int(predicted == actual)
                bucket['brier_sum'] += (probability - actual) ** 2
        elif isinstance(regime_stats, dict):
            for regime, bucket in regime_stats.items():
                if not isinstance(bucket, dict):
                    continue
                count = max(0, int(bucket.get('samples', 0)))
                if count <= 0:
                    continue
                self.regime_stats[str(regime).upper()] = {
                    'samples': count,
                    'positive_count': max(0, min(count, int(bucket.get('positive_count', 0)))),
                    'correct_predictions': max(0, min(count, int(bucket.get('correct_predictions', 0)))),
                    'brier_sum': max(0.0, _finite_probability(bucket.get('brier_score', 0.25)) * count),
                }
        self.pending_predictions = {}
        self.pending_probabilities = {}
        self.pending_regimes = {}
        self.pending_target_timestamps = {}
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
    if not isinstance(payload, dict) or payload.get("model_schema_version") != MODEL_SCHEMA_VERSION:
        logging.info("Discarding ML accuracy history from an older label schema; fresh evidence is required.")
        return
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
            snapshot.get("positive_count"),
            snapshot.get("regime_stats"),
            snapshot.get("history"),
            snapshot.get("brier_score"),
            snapshot.get("log_loss"),
        )
        accuracy_trackers[str(symbol)] = tracker
        restored += 1
    if restored:
        logging.info("Restored ML accuracy history for %s symbols.", restored)


def get_accuracy_tracker(symbol):
    if symbol not in accuracy_trackers:
        accuracy_trackers[symbol] = OnlineAccuracyTracker()
    return accuracy_trackers[symbol]


def get_ml_health_snapshot(now=None, include_history=False):
    """Build a small, JSON-safe ML status payload for the local dashboard."""
    now = now or time.time()
    trackers = {}
    for symbol, tracker in accuracy_trackers.items():
        symbol_snapshot = {
            'accuracy': round(tracker.get_accuracy(), 6),
            'brier_score': round(tracker.get_brier_score(), 6),
            'log_loss': round(tracker.get_log_loss(), 6),
            'samples': tracker.total_count,
            'correct_predictions': tracker.correct_count,
            'positive_count': tracker.positive_count,
            'regime_stats': tracker.get_regime_stats(),
            'evaluated': tracker.total_count >= ML_RELIABILITY_MIN_SAMPLES,
            'reliable': tracker.is_performing_well(),
        }
        if include_history:
            symbol_snapshot['history'] = tracker.export_history()
        trackers[symbol] = symbol_snapshot
    top_features = [
        {'name': name, 'importance': round(float(importance), 4)}
        for name, importance in sorted(feature_importances.items(), key=lambda item: item[1], reverse=True)[:8]
    ]
    return {
        'updated_at': now,
        'model_schema_version': MODEL_SCHEMA_VERSION,
        'label_horizon': ML_LABEL_HORIZON,
        'label_round_trip_cost_pct': ML_ROUND_TRIP_COST_PCT,
        'validation_policy': {
            'min_samples_per_symbol': ML_RELIABILITY_MIN_SAMPLES,
            'min_symbols_for_readiness': 10,
            'min_accuracy': ML_RELIABILITY_MIN_ACCURACY,
            'max_brier_score': ML_RELIABILITY_MAX_BRIER,
            'note': 'Chưa đủ mẫu chỉ dùng để tham khảo; không mở lệnh mới.',
        },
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
            json.dump(
                get_ml_health_snapshot(now, include_history=True),
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        os.replace(temp_path, ML_HEALTH_FILE)
        _last_health_write = now
    except (OSError, TypeError, ValueError) as exc:
        logging.error(f"Could not persist ML health: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# Publish the new label-schema state immediately so a stopped dashboard never
# presents stale reliability scores from the previous directional definition.
_persist_ml_health(force=True)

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
    if int(bundle.get("schema_version", 0)) != MODEL_SCHEMA_VERSION:
        raise ValueError("ML bundle uses an older label schema; retraining is required")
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
                "schema_version": MODEL_SCHEMA_VERSION,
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
    """Build stationary cross-asset features and closed-horizon labels."""
    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(df.columns):
        raise ValueError("ML data is missing required OHLCV columns")
    df_ml = df.copy()
    close = df_ml['close'].replace(0, np.nan)

    if 'RSI' in df_ml:
        rsi = df_ml['RSI']
    else:
        rsi = ta.momentum.RSIIndicator(close, window=14).rsi()

    if 'MACD_line' in df_ml and 'MACD_signal' in df_ml:
        macd_line = df_ml['MACD_line']
        macd_signal = df_ml['MACD_signal']
    else:
        macd = ta.trend.MACD(close)
        macd_line = macd.macd()
        macd_signal = macd.macd_signal()

    if 'BB_upper' in df_ml and 'BB_lower' in df_ml:
        bb_upper = df_ml['BB_upper']
        bb_lower = df_ml['BB_lower']
    else:
        bollinger = ta.volatility.BollingerBands(close)
        bb_upper = bollinger.bollinger_hband()
        bb_lower = bollinger.bollinger_lband()

    if 'ATR' in df_ml:
        atr = df_ml['ATR']
    else:
        atr = ta.volatility.AverageTrueRange(
            df_ml['high'], df_ml['low'], close, window=14
        ).average_true_range()

    if 'ADX' in df_ml:
        adx = df_ml['ADX']
    else:
        adx = ta.trend.ADXIndicator(
            df_ml['high'], df_ml['low'], close, window=14
        ).adx()

    volume_mean = df_ml['volume'].rolling(20).mean()
    volume_std = df_ml['volume'].rolling(20).std().replace(0, np.nan)
    typical_price = (df_ml['high'] + df_ml['low'] + close) / 3.0
    rolling_volume = df_ml['volume'].rolling(20).sum().replace(0, np.nan)
    rolling_vwap = (typical_price * df_ml['volume']).rolling(20).sum() / rolling_volume
    bb_width = (bb_upper - bb_lower).replace(0, np.nan)
    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=50, adjust=False).mean()

    feature_values = {
        'return_1': close.pct_change(1),
        'return_3': close.pct_change(3),
        'return_12': close.pct_change(12),
        'range_pct': (df_ml['high'] - df_ml['low']) / close,
        'body_pct': (close - df_ml['open']) / close,
        'rsi_scaled': rsi / 100.0,
        'macd_pct': macd_line / close,
        'macd_signal_pct': macd_signal / close,
        'macd_hist_pct': (macd_line - macd_signal) / close,
        'bb_width_pct': bb_width / close,
        'bb_position': (close - bb_lower) / bb_width,
        'atr_pct': atr / close,
        'volume_ratio': df_ml['volume'] / volume_mean.replace(0, np.nan),
        'volume_zscore': (df_ml['volume'] - volume_mean) / volume_std,
        'adx_scaled': adx / 100.0,
        'vwap_distance_pct': (close - rolling_vwap) / close,
        'trend_gap_pct': (ema_fast - ema_slow) / close,
    }
    for name, values in feature_values.items():
        df_ml[f'{name}_lag0'] = values
        df_ml[f'{name}_lag1'] = values.shift(1)

    ml_features = [
        column for column in df_ml.columns
        if column.endswith('_lag0') or column.endswith('_lag1')
    ]
    df_ml = df_ml.replace([np.inf, -np.inf], np.nan)
    future_return = close.shift(-ML_LABEL_HORIZON) / close - 1.0
    positions = np.arange(len(df_ml))
    last_closed_position = max(-1, len(df_ml) - 2)
    label_ready = (
        (positions + ML_LABEL_HORIZON <= last_closed_position)
        & future_return.notna().to_numpy()
    )
    df_ml['target'] = np.nan
    positive = future_return > ML_ROUND_TRIP_COST_PCT
    negative = future_return < -ML_ROUND_TRIP_COST_PCT
    directional = label_ready & (positive.to_numpy() | negative.to_numpy())
    # Train on up-versus-down outcomes only. Treating every flat candle as
    # bearish made ``1 - P(up)`` look like a short signal and created a large
    # false-short bias in Futures mode.
    df_ml.loc[directional, 'target'] = positive.loc[directional].astype(int)

    feature_frame = df_ml[ml_features]
    valid_features = feature_frame.notna().all(axis=1)
    valid_features &= positions < len(df_ml) - 1
    feature_frame = feature_frame.loc[valid_features]
    targets = df_ml.loc[feature_frame.index, 'target']
    return feature_frame, targets, ml_features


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
        
        # Labels are only available when the full forward horizon has closed.
        # Keep the latest closed feature row for inference and train only on
        # finite, realized net-return outcomes.
        labeled_rows = y.notna()
        X_train = X.loc[labeled_rows]
        y_train = y.loc[labeled_rows].astype(int)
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
        regime_snapshot = get_market_regime_snapshot(df)
        regime = str(regime_snapshot.get('regime', 'UNKNOWN')).upper()

        # ``_prepare_features`` removes the still-forming final candle, so the
        # final row now belongs to the most recently closed candle.
        if len(df) < 2:
            raise ValueError("Need a forming candle plus one closed candle")
        latest_closed_index = df.index[-2]
        if latest_closed_index not in X.index:
            raise ValueError("Latest closed candle does not have valid ML features")
        current_data = X.loc[[latest_closed_index]]
        
        if not is_model_trained:
            train_online_model(df, symbol=symbol)
        
        # Cập nhật accuracy tracker: Kiểm chứng dự đoán lần trước với kết quả hiện tại
        closed_limit = max(0, len(df) - 2)
        for source_timestamp, target_timestamp in list(tracker.pending_target_timestamps.items()):
            source_positions = [
                index for index, value in enumerate(df['timestamp'])
                if value == source_timestamp
            ]
            target_positions = [
                index for index, value in enumerate(df['timestamp'])
                if value == target_timestamp
            ]
            if not source_positions or not target_positions:
                continue
            source_position = source_positions[0]
            target_position = target_positions[0]
            if target_position > closed_limit:
                continue
            source_close = float(df.iloc[source_position]['close'])
            target_close = float(df.iloc[target_position]['close'])
            if not all(math.isfinite(value) and value > 0 for value in (source_close, target_close)):
                continue
            realized_return = (target_close - source_close) / source_close
            tracker.record_actual(realized_return, target_timestamp, source_timestamp)
            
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
        calibrated_prob = tracker.calibrate_probability(avg_prob, regime)
        regime_reliable, regime_samples = tracker.regime_reliability(regime)
        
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
        target_candle_timestamp = None
        if len(df) >= 3:
            try:
                candle_interval = df.iloc[-2]['timestamp'] - df.iloc[-3]['timestamp']
                target_candle_timestamp = source_candle_timestamp + (candle_interval * ML_LABEL_HORIZON)
            except (TypeError, ValueError):
                target_candle_timestamp = None
        tracker.record_prediction(
            calibrated_prob,
            source_candle_timestamp,
            target_candle_timestamp,
            regime,
        )
        
        # Cảnh báo nếu accuracy quá thấp
        current_accuracy = tracker.get_accuracy()
        if (
            tracker.total_count >= ML_RELIABILITY_MIN_SAMPLES
            and not tracker.is_performing_well()
            and tracker.total_count % ML_RELIABILITY_MIN_SAMPLES == 0
        ):
            logging.warning(
                f"⚠️ [ML ACCURACY] Mô hình AI dự đoán kém: {current_accuracy:.1%} accuracy "
                f"trên {tracker.total_count} lần. Cân nhắc giảm trọng số ML."
            )
        
        result = {
            'prob': calibrated_prob,
            'raw_prob': avg_prob,
            'calibration_strength': min(1.0, tracker.total_count / 40.0),
            'confidence': confidence,
            'accuracy': current_accuracy,
            'brier_score': tracker.get_brier_score(),
            'log_loss': tracker.get_log_loss(),
            'is_reliable': tracker.is_performing_well(),
            'regime': regime,
            'regime_samples': regime_samples,
            'regime_reliable': regime_reliable,
        }
        latest_predictions[symbol] = {
            'prob': round(calibrated_prob, 6),
            'raw_prob': round(avg_prob, 6),
            'calibration_strength': round(result['calibration_strength'], 6),
            'confidence': round(confidence, 6),
            'accuracy': round(current_accuracy, 6),
            'brier_score': round(tracker.get_brier_score(), 6),
            'log_loss': round(tracker.get_log_loss(), 6),
            'reliable': result['is_reliable'],
            'regime': regime,
            'regime_samples': regime_samples,
            'regime_reliable': regime_reliable,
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
            'brier_score': 0.25,
            'log_loss': math.log(2.0),
            'is_reliable': False
        }
