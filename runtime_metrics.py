"""Small, bounded runtime observability store for the trading bot."""

import json
import math
import os
import tempfile
import threading
import time
from collections import deque


RUNTIME_METRICS_FILE = 'runtime_metrics.json'
MAX_EVENTS = 300
MAX_CACHE_BUCKETS = 32
MAX_MARKET_TYPES = 16
MAX_MARKET_SYMBOLS = 100
MAX_LATENCY_STAGES = 32
PERSIST_RETRY_SECONDS = 5.0


def _number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


class RuntimeMetrics:
    """Track latency and market-filter outcomes without growing unbounded."""

    def __init__(self, path=RUNTIME_METRICS_FILE, max_events=MAX_EVENTS):
        self.path = path
        self.max_events = max(50, int(max_events))
        self.lock = threading.RLock()
        self.latencies = {}
        self.market = {
            'accepted': 0,
            'filtered': 0,
            'unavailable': 0,
            'last_symbols': {},
        }
        self.cache = {}
        self.execution = {
            'complete': 0,
            'partial': 0,
            'rejected': 0,
            'error': 0,
            'by_market': {},
            'reduce_only': 0,
        }
        self.errors = deque(maxlen=50)
        self.events_since_persist = 0
        self.last_persist = 0.0
        self.last_persist_attempt = 0.0
        self._load()

    def _load(self):
        try:
            with open(self.path, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        loaded_latencies = payload.get('latencies', {})
        if isinstance(loaded_latencies, dict):
            for stage, values in list(loaded_latencies.items())[-MAX_LATENCY_STAGES:]:
                if not isinstance(values, dict):
                    continue
                samples = values.get('samples', [])
                if not isinstance(samples, list):
                    samples = []
                self.latencies[str(stage)] = deque(
                    [max(0.0, _number(value)) for value in samples[-self.max_events:]],
                    maxlen=self.max_events,
                )
        loaded_market = payload.get('market', {})
        if isinstance(loaded_market, dict):
            for key in ('accepted', 'filtered', 'unavailable'):
                self.market[key] = max(0, int(_number(loaded_market.get(key))))
            symbols = loaded_market.get('last_symbols', {})
            if isinstance(symbols, dict):
                self.market['last_symbols'] = {
                    str(symbol): item for symbol, item in list(symbols.items())[-100:]
                    if isinstance(item, dict)
                }
        errors = payload.get('errors', [])
        if isinstance(errors, list):
            self.errors.extend(item for item in errors[-50:] if isinstance(item, dict))
        loaded_cache = payload.get('cache', {})
        if isinstance(loaded_cache, dict):
            for name, values in list(loaded_cache.items())[-MAX_CACHE_BUCKETS:]:
                if not isinstance(values, dict):
                    continue
                self.cache[str(name)] = {
                    'hits': max(0, int(_number(values.get('hits')))),
                    'misses': max(0, int(_number(values.get('misses')))),
                    'writes': max(0, int(_number(values.get('writes')))),
                }
        loaded_execution = payload.get('execution', {})
        if isinstance(loaded_execution, dict):
            for outcome in ('complete', 'partial', 'rejected', 'error', 'reduce_only'):
                self.execution[outcome] = max(0, int(_number(loaded_execution.get(outcome))))
            by_market = loaded_execution.get('by_market', {})
            if isinstance(by_market, dict):
                self.execution['by_market'] = {
                    str(market): {
                        outcome: max(0, int(_number(values.get(outcome))))
                        for outcome in ('complete', 'partial', 'rejected', 'error')
                    }
                    for market, values in list(by_market.items())[-MAX_MARKET_TYPES:]
                    if isinstance(values, dict)
                }
        self.last_persist = _number(payload.get('updated_at'))
        self.last_persist_attempt = self.last_persist

    def _should_persist_unlocked(self):
        now = time.time()
        due = self.events_since_persist >= 20 or now - self.last_persist >= 30
        return due and now - self.last_persist_attempt >= PERSIST_RETRY_SECONDS

    @staticmethod
    def _percentile(values, percentile):
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(len(ordered) - 1, lower + 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def record_latency(self, stage, duration_ms, symbol=None, status='ok'):
        duration_ms = max(0.0, _number(duration_ms))
        stage = str(stage or 'other')[:40]
        with self.lock:
            if stage not in self.latencies and len(self.latencies) >= MAX_LATENCY_STAGES:
                stage = 'other'
                if stage not in self.latencies:
                    self.latencies.pop(next(iter(self.latencies)), None)
            samples = self.latencies.setdefault(
                stage, deque(maxlen=self.max_events)
            )
            samples.append(duration_ms)
            self.events_since_persist += 1
            if status != 'ok':
                self.errors.append({
                    'timestamp': time.time(),
                    'stage': str(stage),
                    'symbol': str(symbol or ''),
                    'status': str(status)[:80],
                })
            if self._should_persist_unlocked():
                self._persist_unlocked()

    def record_market(self, symbol, status, quote_volume=None, reason=''):
        status = str(status or 'filtered').lower()
        with self.lock:
            if status == 'accepted':
                self.market['accepted'] += 1
            elif status == 'unavailable':
                self.market['unavailable'] += 1
            else:
                self.market['filtered'] += 1
            symbol = str(symbol)
            if symbol not in self.market['last_symbols'] and len(self.market['last_symbols']) >= MAX_MARKET_SYMBOLS:
                self.market['last_symbols'].pop(next(iter(self.market['last_symbols'])), None)
            self.market['last_symbols'][symbol] = {
                'status': status,
                'quote_volume': _number(quote_volume, 0.0),
                'reason': str(reason or '')[:120],
                'updated_at': time.time(),
            }
            self.events_since_persist += 1
            if self._should_persist_unlocked():
                self._persist_unlocked()

    def record_cache(self, name, outcome):
        """Track bounded cache outcomes without logging every cache hit."""
        name = str(name or 'unknown')[:40]
        outcome = str(outcome or '').lower()
        if outcome not in {'hit', 'miss', 'write'}:
            return
        with self.lock:
            if name not in self.cache and len(self.cache) >= MAX_CACHE_BUCKETS:
                self.cache.pop(next(iter(self.cache)), None)
            bucket = self.cache.setdefault(name, {'hits': 0, 'misses': 0, 'writes': 0})
            bucket[{'hit': 'hits', 'miss': 'misses', 'write': 'writes'}[outcome]] += 1
            self.events_since_persist += 1
            if self._should_persist_unlocked():
                self._persist_unlocked()

    def record_execution(self, outcome, market_type='unknown', reduce_only=False):
        """Record bounded order outcomes for execution and risk observability."""
        outcome = str(outcome or 'error').lower()
        if outcome not in {'complete', 'partial', 'rejected', 'error'}:
            outcome = 'error'
        market = str(market_type or 'unknown').lower()[:20]
        with self.lock:
            if market not in self.execution['by_market'] and len(self.execution['by_market']) >= MAX_MARKET_TYPES:
                market = 'other'
                if market not in self.execution['by_market']:
                    self.execution['by_market'].pop(next(iter(self.execution['by_market'])), None)
            self.execution[outcome] += 1
            if reduce_only:
                self.execution['reduce_only'] += 1
            bucket = self.execution['by_market'].setdefault(
                market, {'complete': 0, 'partial': 0, 'rejected': 0, 'error': 0}
            )
            bucket[outcome] += 1
            self.events_since_persist += 1
            if self._should_persist_unlocked():
                self._persist_unlocked()

    def _snapshot_unlocked(self, updated_at=None, include_samples=False):
        latency_snapshot = {}
        for stage, samples in self.latencies.items():
            values = list(samples)
            latency_snapshot[stage] = {
                'count': len(values),
                'avg_ms': round(sum(values) / len(values), 3) if values else 0.0,
                'p50_ms': round(self._percentile(values, 0.50), 3),
                'p95_ms': round(self._percentile(values, 0.95), 3),
                'max_ms': round(max(values), 3) if values else 0.0,
            }
            if include_samples:
                # Keep the bounded raw window so p50/p95 survive a process restart.
                latency_snapshot[stage]['samples'] = [round(value, 3) for value in values]
        return {
            'schema_version': 1,
            'updated_at': updated_at if updated_at is not None else (self.last_persist or time.time()),
            'latencies': latency_snapshot,
            'market': {
                **self.market,
                'last_symbols': dict(self.market['last_symbols']),
            },
            'cache': {name: dict(values) for name, values in self.cache.items()},
            'execution': {
                **{key: value for key, value in self.execution.items() if key != 'by_market'},
                'by_market': {
                    market: dict(values)
                    for market, values in self.execution['by_market'].items()
                },
            },
            'errors': list(self.errors),
        }

    def snapshot(self):
        with self.lock:
            return self._snapshot_unlocked()

    def _persist_unlocked(self):
        directory = os.path.dirname(os.path.abspath(self.path))
        temp_path = None
        persisted_at = time.time()
        self.last_persist_attempt = persisted_at
        try:
            fd, temp_path = tempfile.mkstemp(
                dir=directory, prefix='.runtime-metrics-', suffix='.json.tmp'
            )
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(
                    self._snapshot_unlocked(updated_at=persisted_at, include_samples=True),
                    handle,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.events_since_persist = 0
            self.last_persist = persisted_at
        except (OSError, TypeError, ValueError):
            # Metrics must never interrupt market data or order handling.
            pass
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


runtime_metrics = RuntimeMetrics()
