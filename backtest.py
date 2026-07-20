import pandas as pd
import math
from ta.trend import MACD, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import logging
from config import resolve_exchange_symbol


ROUND_TRIP_FEE_PCT = 0.004  # Spot fee model: 0.2% at entry + 0.2% at exit.
WALK_FORWARD_TRAIN_WINDOW = 500
WALK_FORWARD_TEST_WINDOW = 150
WALK_FORWARD_STEP = 150
WALK_FORWARD_MIN_TRADES = 5
DEFAULT_SLIPPAGE_PCT = 0.001
DEFAULT_FUTURES_FUNDING_PCT = 0.0003


def _normalize_cost_model(cost_model=None):
    model = cost_model if isinstance(cost_model, dict) else {}

    def nonnegative(value, default):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return max(0.0, value) if math.isfinite(value) else default

    fee_pct = nonnegative(model.get('fee_pct'), ROUND_TRIP_FEE_PCT)
    slippage_pct = nonnegative(model.get('slippage_pct'), 0.0)
    funding_pct = nonnegative(model.get('funding_pct'), 0.0)
    return {
        'fee_pct': fee_pct,
        'slippage_pct': slippage_pct,
        'funding_pct': funding_pct,
        'total_cost_pct': fee_pct + slippage_pct + funding_pct,
    }


def _net_trade_return(entry_price, exit_price, position_type, total_cost_pct=ROUND_TRIP_FEE_PCT):
    try:
        entry_price = float(entry_price)
        exit_price = float(exit_price)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(value) and value > 0 for value in (entry_price, exit_price)):
        return 0.0
    direction = 1.0 if position_type == 'LONG' else -1.0
    try:
        total_cost_pct = float(total_cost_pct)
    except (TypeError, ValueError):
        total_cost_pct = ROUND_TRIP_FEE_PCT
    if not math.isfinite(total_cost_pct):
        total_cost_pct = ROUND_TRIP_FEE_PCT
    total_cost_pct = max(0.0, total_cost_pct)
    return direction * (exit_price - entry_price) / entry_price - total_cost_pct


def _normalize_strategy_params(params):
    params = params if isinstance(params, dict) else {}
    return {
        'atr_sl_mult': max(0.5, min(4.0, float(params.get('atr_sl_mult', params.get('ATR_MULTIPLIER', 1.5))))),
        'atr_tp_mult': max(1.0, min(8.0, float(params.get('atr_tp_mult', params.get('ATR_MULTIPLIER', 3.0) * 2.0)))),
        'rsi_thresh': max(50.0, min(90.0, float(params.get('rsi_thresh', params.get('RSI_THRESH', 70))))),
    }


def _profit_factor(gross_profit, gross_loss):
    if gross_loss > 0:
        return gross_profit / gross_loss
    return 10.0 if gross_profit > 0 else 0.0


def _prepare_walk_forward_frame(df):
    """Prepare closed-candle indicators once for chronological evaluation."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError('walk-forward data must be a pandas DataFrame')
    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(df.columns):
        raise ValueError('walk-forward data is missing OHLCV columns')
    frame = df.copy()
    if len(frame) > 1:
        frame = frame.iloc[:-1].copy()
    macd = MACD(close=frame['close'])
    frame['MACD_line'] = macd.macd()
    frame['MACD_signal'] = macd.macd_signal()
    frame['RSI'] = RSIIndicator(close=frame['close'], window=14).rsi()
    frame['ATR'] = AverageTrueRange(
        high=frame['high'], low=frame['low'], close=frame['close'], window=14
    ).average_true_range()
    frame['ADX'] = ADXIndicator(
        high=frame['high'], low=frame['low'], close=frame['close'], window=14
    ).adx()
    return frame


def _simulate_parameter_set(frame, params, start, end, cost_model=None):
    """Simulate one closed-candle window without using candles after ``end``."""
    params = _normalize_strategy_params(params)
    total_cost_pct = _normalize_cost_model(cost_model)['total_cost_pct']
    start = max(35, int(start))
    end = min(len(frame), int(end))
    if end - start < 3:
        return {
            'net_return': 0.0,
            'profit_factor': 0.0,
            'max_drawdown': 0.0,
            'trades': 0,
            'wins': 0,
            'gross_profit': 0.0,
            'gross_loss': 0.0,
        }

    position_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    returns = []

    for index in range(start, end - 1):
        current = frame.iloc[index]
        previous = frame.iloc[index - 1]
        next_candle = frame.iloc[index + 1]
        values = (
            current['MACD_line'], current['MACD_signal'], current['RSI'], current['ATR'],
            previous['MACD_line'], previous['MACD_signal'], next_candle['open'],
            next_candle['high'], next_candle['low'],
        )
        if not all(math.isfinite(float(value)) for value in values):
            continue

        if position_type is None:
            bullish_cross = previous['MACD_line'] <= previous['MACD_signal'] and current['MACD_line'] > current['MACD_signal']
            bearish_cross = previous['MACD_line'] >= previous['MACD_signal'] and current['MACD_line'] < current['MACD_signal']
            if bullish_cross and current['RSI'] < params['rsi_thresh']:
                position_type = 'LONG'
                entry_price = float(next_candle['open'])
                sl_price = entry_price - params['atr_sl_mult'] * float(current['ATR'])
                tp_price = entry_price + params['atr_tp_mult'] * float(current['ATR'])
            elif bearish_cross and current['RSI'] > 100.0 - params['rsi_thresh']:
                position_type = 'SHORT'
                entry_price = float(next_candle['open'])
                sl_price = entry_price + params['atr_sl_mult'] * float(current['ATR'])
                tp_price = entry_price - params['atr_tp_mult'] * float(current['ATR'])
            continue

        exit_price = None
        if position_type == 'LONG':
            if float(next_candle['low']) <= sl_price:
                exit_price = sl_price
            elif float(next_candle['high']) >= tp_price:
                exit_price = tp_price
        elif position_type == 'SHORT':
            if float(next_candle['high']) >= sl_price:
                exit_price = sl_price
            elif float(next_candle['low']) <= tp_price:
                exit_price = tp_price
        if exit_price is not None:
            returns.append(_net_trade_return(
                entry_price, exit_price, position_type, total_cost_pct
            ))
            position_type = None

    if position_type is not None:
        returns.append(_net_trade_return(
            entry_price,
            float(frame.iloc[end - 1]['close']),
            position_type,
            total_cost_pct,
        ))

    equity = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for result in returns:
        equity *= max(0.0, 1.0 + result)
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)
    gross_profit = sum(result for result in returns if result > 0)
    gross_loss = abs(sum(result for result in returns if result < 0))
    return {
        'net_return': equity - 1.0,
        'profit_factor': _profit_factor(gross_profit, gross_loss),
        'max_drawdown': max_drawdown,
        'trades': len(returns),
        'wins': sum(1 for result in returns if result > 0),
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
    }


def _aggregate_walk_forward_metrics(metrics):
    metrics = [item for item in metrics if isinstance(item, dict)]
    total_trades = sum(int(item.get('trades', 0)) for item in metrics)
    wins = sum(int(item.get('wins', 0)) for item in metrics)
    gross_profit = sum(float(item.get('gross_profit', 0.0)) for item in metrics)
    gross_loss = sum(float(item.get('gross_loss', 0.0)) for item in metrics)
    equity = 1.0
    for item in metrics:
        equity *= max(0.0, 1.0 + float(item.get('net_return', 0.0)))
    fold_returns = [float(item.get('net_return', 0.0)) for item in metrics]
    positive_folds = sum(1 for value in fold_returns if value > 0)
    return {
        'net_return': equity - 1.0,
        'profit_factor': _profit_factor(gross_profit, gross_loss),
        'max_drawdown': max((float(item.get('max_drawdown', 0.0)) for item in metrics), default=0.0),
        'trades': total_trades,
        'wins': wins,
        'win_rate': wins / total_trades if total_trades else 0.0,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'folds': len(metrics),
        'positive_folds': positive_folds,
        'positive_fold_ratio': positive_folds / len(metrics) if metrics else 0.0,
        'worst_fold_return': min(fold_returns, default=0.0),
    }


def _detect_walk_forward_regime(frame):
    """Classify the current closed-candle regime for candidate generation."""
    if len(frame) < 50:
        return 'UNKNOWN'
    try:
        adx_values = frame['ADX'].dropna()
        returns = frame['close'].pct_change().dropna()
        if adx_values.empty or returns.empty:
            return 'UNKNOWN'
        adx = float(adx_values.iloc[-1])
        volatility_pct = float(returns.tail(50).std() * 100.0)
        if not math.isfinite(adx) or not math.isfinite(volatility_pct):
            return 'UNKNOWN'
        if adx > 25:
            return 'HIGH_VOLATILITY' if volatility_pct > 1.5 else 'TRENDING'
        return 'MEAN_REVERTING'
    except (KeyError, TypeError, ValueError, IndexError):
        return 'UNKNOWN'


def generate_candidate_grid(champion_params, regime='UNKNOWN'):
    """Generate a bounded local grid; candidates remain manual-review only."""
    champion = _normalize_strategy_params(champion_params)
    regime = str(regime or 'UNKNOWN').upper()
    if regime == 'TRENDING':
        sl_factors = (0.9, 1.0, 1.1)
        tp_factors = (1.0, 1.15, 1.3)
        rsi_offsets = (-3, 0, 3)
    elif regime == 'HIGH_VOLATILITY':
        sl_factors = (1.0, 1.15, 1.3)
        tp_factors = (1.0, 1.15, 1.3)
        rsi_offsets = (-5, 0, 5)
    elif regime == 'MEAN_REVERTING':
        sl_factors = (0.8, 0.9, 1.0)
        tp_factors = (0.85, 1.0, 1.1)
        rsi_offsets = (-5, 0, 5)
    else:
        sl_factors = (0.9, 1.0, 1.1)
        tp_factors = (0.9, 1.0, 1.15)
        rsi_offsets = (-5, 0, 5)

    candidates = []
    seen = set()
    champion_key = tuple(champion.values())
    for sl_factor in sl_factors:
        for tp_factor in tp_factors:
            for rsi_offset in rsi_offsets:
                candidate = _normalize_strategy_params({
                    'atr_sl_mult': champion['atr_sl_mult'] * sl_factor,
                    'atr_tp_mult': champion['atr_tp_mult'] * tp_factor,
                    'rsi_thresh': champion['rsi_thresh'] + rsi_offset,
                })
                key = tuple(candidate.values())
                if key == champion_key or key in seen:
                    continue
                seen.add(key)
                candidates.append(candidate)
    return candidates


def _training_selection_score(metrics):
    trades = int(metrics.get('trades', 0))
    if trades <= 0:
        return -1_000_000.0
    net_return = float(metrics.get('net_return', 0.0))
    drawdown = float(metrics.get('max_drawdown', 0.0))
    profit_factor = min(3.0, max(0.0, float(metrics.get('profit_factor', 0.0))))
    return net_return - 0.5 * drawdown + 0.002 * profit_factor


def _params_key(params):
    normalized = _normalize_strategy_params(params)
    return (
        f"sl={normalized['atr_sl_mult']:.4f}|"
        f"tp={normalized['atr_tp_mult']:.4f}|"
        f"rsi={normalized['rsi_thresh']:.2f}"
    )


def select_challenger(champion_metrics, challenger_metrics, min_improvement=0.005):
    """Approve a candidate only when out-of-sample risk-adjusted results improve."""
    champion = champion_metrics if isinstance(champion_metrics, dict) else {}
    challenger = challenger_metrics if isinstance(challenger_metrics, dict) else {}
    reasons = []
    if int(challenger.get('trades', 0)) < WALK_FORWARD_MIN_TRADES:
        reasons.append('insufficient out-of-sample trades')
    if float(challenger.get('net_return', 0.0)) <= float(champion.get('net_return', 0.0)) + min_improvement:
        reasons.append('net return improvement is below the safety margin')
    challenger_pf = float(challenger.get('profit_factor', 0.0))
    champion_pf = float(champion.get('profit_factor', 0.0))
    if int(challenger.get('folds', 0)) >= 2 and float(challenger.get('positive_fold_ratio', 0.0)) < 0.50:
        reasons.append('challenger is profitable in fewer than half of out-of-sample folds')
    if challenger_pf < max(1.0, champion_pf * 0.95):
        reasons.append('profit factor is not stable enough')
    if float(challenger.get('max_drawdown', 0.0)) > float(champion.get('max_drawdown', 0.0)) + 0.02:
        reasons.append('drawdown increased beyond tolerance')
    return {
        'approved': not reasons,
        'reasons': reasons or ['challenger passed the out-of-sample gates'],
    }


def walk_forward_compare(df, champion_params, candidate_params, train_window=WALK_FORWARD_TRAIN_WINDOW,
                         test_window=WALK_FORWARD_TEST_WINDOW, step=WALK_FORWARD_STEP,
                         cost_model=None):
    """Compare champion and challenger across chronological train/test folds."""
    frame = _prepare_walk_forward_frame(df)
    champion_params = _normalize_strategy_params(champion_params)
    candidate_items = candidate_params if isinstance(candidate_params, list) else [candidate_params]
    candidates = []
    seen_candidates = set()
    for candidate in candidate_items:
        normalized = _normalize_strategy_params(candidate)
        key = _params_key(normalized)
        if key not in seen_candidates and key != _params_key(champion_params):
            seen_candidates.add(key)
            candidates.append(normalized)
    candidate_pool = [champion_params, *candidates]
    train_window = max(50, int(train_window))
    test_window = max(20, int(test_window))
    step = max(1, int(step))
    if len(frame) < train_window + test_window:
        return {'status': 'insufficient_data', 'folds': [], 'champion': _aggregate_walk_forward_metrics([]), 'challenger': _aggregate_walk_forward_metrics([])}

    champion_folds = []
    challenger_folds = []
    folds = []
    for test_start in range(train_window, len(frame) - test_window + 1, step):
        test_end = test_start + test_window
        train_start = max(35, test_start - train_window)
        # Candidate selection happens on the training slice only.
        training_results = [
            (
                _training_selection_score(
                    _simulate_parameter_set(
                        frame, params, train_start, test_start, cost_model
                    )
                ),
                params,
            )
            for params in candidate_pool
        ]
        selected_params = max(training_results, key=lambda item: item[0])[1]
        champion_test = _simulate_parameter_set(
            frame, champion_params, test_start, test_end, cost_model
        )
        challenger_test = _simulate_parameter_set(
            frame, selected_params, test_start, test_end, cost_model
        )
        champion_folds.append(champion_test)
        challenger_folds.append(challenger_test)
        folds.append({
            'test_start': test_start,
            'test_end': test_end,
            'selected_params': _normalize_strategy_params(selected_params),
            'champion': champion_test,
            'challenger': challenger_test,
        })

    champion = _aggregate_walk_forward_metrics(champion_folds)
    challenger = _aggregate_walk_forward_metrics(challenger_folds)
    decision = select_challenger(champion, challenger)
    selection_counts = {}
    selected_params_by_key = {}
    for fold in folds:
        key = _params_key(fold['selected_params'])
        selection_counts[key] = selection_counts.get(key, 0) + 1
        selected_params_by_key[key] = fold['selected_params']
    recommended_params = None
    if selection_counts:
        recommended_key = max(selection_counts, key=selection_counts.get)
        recommended_params = selected_params_by_key[recommended_key]
    return {
        'status': 'challenger_passed' if decision['approved'] else 'challenger_rejected',
        'folds': folds,
        'champion': champion,
        'challenger': challenger,
        'decision': decision,
        'candidate_count': len(candidates),
        'selection_counts': selection_counts,
        'recommended_params': recommended_params,
        'regime': _detect_walk_forward_regime(frame),
        'cost_model': _normalize_cost_model(cost_model),
    }


def run_walk_forward_optimization(exchange, symbol, timeframe='5m', limit=1000,
                                  champion_params=None, candidate_params=None,
                                  market_type='spot', cost_model=None):
    """Fetch closed candles and produce a manual-review-only challenger report."""
    try:
        exchange_symbol = resolve_exchange_symbol(exchange, symbol)
        if not exchange_symbol:
            return {"status": "unavailable", "symbol": symbol, "candidate_count": 0}
        bars = exchange.fetch_ohlcv(exchange_symbol, timeframe, limit=limit)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        champion_params = _normalize_strategy_params(champion_params or {})
        regime = _detect_walk_forward_regime(_prepare_walk_forward_frame(df))
        if candidate_params is None:
            candidate_grid = generate_candidate_grid(champion_params, regime)
        elif isinstance(candidate_params, list):
            candidate_grid = [
                _normalize_strategy_params(candidate) for candidate in candidate_params
            ]
        else:
            candidate_grid = [_normalize_strategy_params(candidate_params)]
        market_type = str(market_type or 'spot').lower()
        if cost_model is None:
            cost_model = {
                'fee_pct': ROUND_TRIP_FEE_PCT,
                'slippage_pct': DEFAULT_SLIPPAGE_PCT,
                'funding_pct': (
                    DEFAULT_FUTURES_FUNDING_PCT if market_type == 'future' else 0.0
                ),
            }
        result = walk_forward_compare(
            df,
            champion_params,
            candidate_grid,
            cost_model=cost_model,
        )
        result['symbol'] = symbol
        result['timeframe'] = timeframe
        result['generated_at'] = pd.Timestamp.utcnow().timestamp()
        result['champion_params'] = champion_params
        result['challenger_params'] = result.get('recommended_params')
        result['candidate_grid'] = candidate_grid
        result['market_type'] = market_type
        return result
    except (OSError, TypeError, ValueError, KeyError) as exc:
        logging.error('Walk-forward optimization failed for %s: %s', symbol, exc)
        return {
            'status': 'error',
            'symbol': symbol,
            'timeframe': timeframe,
            'error': str(exc),
        }

def run_auto_optimization(exchange, symbol, timeframe='5m', limit=1000):
    """
    Chạy mô phỏng 1000 nến quá khứ để tìm ra bộ thông số tối ưu nhất
    cho tình hình thị trường hiện tại.
    Trả về: dictionary {'ATR_MULTIPLIER': float, 'RSI_THRESH': int}
    """
    logging.info(f"🔬 Bắt đầu quá trình Tự Động Tối Ưu Hóa (Auto-Optimization) cho {symbol}...")
    try:
        exchange_symbol = resolve_exchange_symbol(exchange, symbol)
        if not exchange_symbol:
            logging.warning("Skipping auto-optimization for unavailable Futures symbol %s", symbol)
            return {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}
        bars = exchange.fetch_ohlcv(exchange_symbol, timeframe, limit=limit)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        # The final OHLCV item is still forming. It must not decide an optimizer's
        # parameters or be treated as an executable historical candle.
        df = df.iloc[:-1].copy()
        if len(df) < 37:
            return {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}
        
        atr_multipliers = [1.0, 1.2, 1.5, 1.8, 2.0]
        rsi_thresholds = [65, 70, 75, 80]
        
        best_profit = -9999
        # Mặc định trả về thông số tiêu chuẩn nếu có lỗi
        best_params = {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}
        
        for atr_mult in atr_multipliers:
            for rsi_thresh in rsi_thresholds:
                df_sim = df.copy()
                macd = MACD(close=df_sim['close'])
                df_sim['MACD_line'] = macd.macd()
                df_sim['MACD_signal'] = macd.macd_signal()
                df_sim['RSI'] = RSIIndicator(close=df_sim['close'], window=14).rsi()
                df_sim['ATR'] = AverageTrueRange(high=df_sim['high'], low=df_sim['low'], close=df_sim['close'], window=14).average_true_range()
                
                in_position = False
                position_type = None
                entry_price = 0
                sl_price = 0
                tp_price = 0
                profit_pct = 0
                
                for i in range(35, len(df_sim) - 1):
                    curr = df_sim.iloc[i]
                    prev = df_sim.iloc[i-1]
                    next_candle = df_sim.iloc[i+1]
                    
                    if not in_position:
                        macd_cross_up = prev['MACD_line'] <= prev['MACD_signal'] and curr['MACD_line'] > curr['MACD_signal']
                        macd_cross_down = prev['MACD_line'] >= prev['MACD_signal'] and curr['MACD_line'] < curr['MACD_signal']
                        
                        if macd_cross_up and curr['RSI'] < rsi_thresh:
                            if not math.isfinite(float(curr['ATR'])) or curr['ATR'] <= 0:
                                continue
                            in_position = True
                            position_type = 'LONG'
                            entry_price = next_candle['open'] # Realistic entry at next open
                            sl_price = entry_price - (atr_mult * curr['ATR'])
                            tp_price = entry_price + ((atr_mult * 2.0) * curr['ATR']) 
                        elif macd_cross_down and curr['RSI'] > (100 - rsi_thresh):
                            if not math.isfinite(float(curr['ATR'])) or curr['ATR'] <= 0:
                                continue
                            in_position = True
                            position_type = 'SHORT'
                            entry_price = next_candle['open']
                            sl_price = entry_price + (atr_mult * curr['ATR'])
                            tp_price = entry_price - ((atr_mult * 2.0) * curr['ATR'])
                    else:
                        if position_type == 'LONG':
                            if next_candle['low'] <= sl_price:
                                profit_pct += _net_trade_return(entry_price, sl_price, position_type)
                                in_position = False
                            elif next_candle['high'] >= tp_price:
                                profit_pct += _net_trade_return(entry_price, tp_price, position_type)
                                in_position = False
                        elif position_type == 'SHORT':
                            if next_candle['high'] >= sl_price:
                                profit_pct += _net_trade_return(entry_price, sl_price, position_type)
                                in_position = False
                            elif next_candle['low'] <= tp_price:
                                profit_pct += _net_trade_return(entry_price, tp_price, position_type)
                                in_position = False

                if in_position:
                    profit_pct += _net_trade_return(entry_price, df_sim.iloc[-1]['close'], position_type)
                
                if profit_pct > best_profit:
                    best_profit = profit_pct
                    best_params = {'ATR_MULTIPLIER': atr_mult, 'RSI_THRESH': rsi_thresh}

        logging.info(f"✅ Hoàn tất Tối Ưu. Lợi nhuận mô phỏng: {best_profit*100:.2f}%. Bộ thông số vàng: {best_params}")
        return best_params
        
    except Exception as e:
        logging.error(f"Lỗi khi chạy Auto-Optimization: {e}")
        return {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}

if __name__ == "__main__":
    # Test độc lập
    import ccxt
    ex = ccxt.binance()
    res = run_auto_optimization(ex, 'BTC/USDT')
    print(res)
