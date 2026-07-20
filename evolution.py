import random
import logging
import math
import pandas as pd
from ta.trend import MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
from config import resolve_exchange_symbol

ROUND_TRIP_FEE_PCT = 0.004


def _net_trade_return(entry_price, exit_price):
    try:
        entry_price = float(entry_price)
        exit_price = float(exit_price)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(value) and value > 0 for value in (entry_price, exit_price)):
        return 0.0
    return (exit_price - entry_price) / entry_price - ROUND_TRIP_FEE_PCT


class GeneticEvolutionEngine:
    def __init__(self, exchange, symbol, population_size=50, generations=5):
        self.exchange = exchange
        self.symbol = symbol
        self.population_size = max(2, int(population_size))
        self.generations = max(0, int(generations))
        
    def generate_random_genome(self):
        return {
            'rsi_thresh': random.randint(30, 80),
            'atr_sl_mult': round(random.uniform(1.0, 3.0), 2),
            'atr_tp_mult': round(random.uniform(1.5, 5.0), 2),
        }
        
    def calculate_fitness(self, df_sim, genome):
        rsi_thresh = genome['rsi_thresh']
        atr_sl_mult = genome['atr_sl_mult']
        atr_tp_mult = genome['atr_tp_mult']
        
        in_position = False
        entry_price = 0
        sl_price = 0
        tp_price = 0
        profit_pct = 0
        
        for i in range(35, len(df_sim) - 1):
            curr = df_sim.iloc[i]
            prev = df_sim.iloc[i-1]
            next_candle = df_sim.iloc[i+1]
            required_values = (
                curr['MACD_line'], curr['MACD_signal'], curr['RSI'], curr['ATR'],
                prev['MACD_line'], prev['MACD_signal'], next_candle['open'],
                next_candle['high'], next_candle['low'],
            )
            if not all(math.isfinite(float(value)) for value in required_values):
                continue
            
            if not in_position:
                macd_cross_up = prev['MACD_line'] <= prev['MACD_signal'] and curr['MACD_line'] > curr['MACD_signal']
                if macd_cross_up and curr['RSI'] < rsi_thresh:
                    in_position = True
                    entry_price = next_candle['open']
                    sl_price = entry_price - (atr_sl_mult * curr['ATR'])
                    tp_price = entry_price + (atr_tp_mult * curr['ATR']) 
            else:
                if next_candle['low'] <= sl_price:
                    profit_pct += _net_trade_return(entry_price, sl_price)
                    in_position = False
                elif next_candle['high'] >= tp_price:
                    profit_pct += _net_trade_return(entry_price, tp_price)
                    in_position = False
        if in_position and len(df_sim):
            profit_pct += _net_trade_return(entry_price, df_sim.iloc[-1]['close'])
        return profit_pct

    def run_evolution(self):
        logging.info(f"🧬 Khởi động Máy Tiến Hóa Darwin (Genetic Algorithm) cho {self.symbol}")
        try:
            exchange_symbol = resolve_exchange_symbol(self.exchange, self.symbol)
            if not exchange_symbol:
                logging.warning("Skipping evolution for unavailable Futures symbol %s", self.symbol)
                return None
            bars = self.exchange.fetch_ohlcv(exchange_symbol, '5m', limit=1000)
            df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            # Never reward an unfinished candle in an evolutionary evaluation.
            df = df.iloc[:-1].copy()
            if len(df) < 37:
                logging.warning("Not enough closed candles to evolve %s", self.symbol)
                return None
            
            macd = MACD(close=df['close'])
            df['MACD_line'] = macd.macd()
            df['MACD_signal'] = macd.macd_signal()
            df['RSI'] = RSIIndicator(close=df['close'], window=14).rsi()
            df['ATR'] = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14).average_true_range()
            
            population = [self.generate_random_genome() for _ in range(self.population_size)]
            
            if self.generations <= 0:
                scored_population = []
                for genome in population:
                    score = self.calculate_fitness(df, genome)
                    scored_population.append((score, genome))
                scored_population.sort(key=lambda x: x[0], reverse=True)
                best_score, best_genome = scored_population[0]
                logging.info(f"🏆 Không tiến hóa. Tốt nhất hiện tại: {best_score*100:.2f}%")
                return best_genome
            
            for gen in range(self.generations):
                # Chấm điểm (Tính Fitness)
                scored_population = []
                for genome in population:
                    score = self.calculate_fitness(df, genome)
                    scored_population.append((score, genome))
                    
                # Sắp xếp từ cao xuống thấp
                scored_population.sort(key=lambda x: x[0], reverse=True)
                
                # Cắt bỏ 50% yếu kém
                survivor_count = max(1, (self.population_size + 1) // 2)
                survivors = [x[1] for x in scored_population[:survivor_count]]
                
                # Sinh sản & Đột biến (Crossover & Mutation)
                new_generation = []
                while len(new_generation) < self.population_size - len(survivors):
                    parent1 = random.choice(survivors)
                    parent2 = random.choice(survivors)
                    
                    child = {
                        'rsi_thresh': parent1['rsi_thresh'] if random.random() > 0.5 else parent2['rsi_thresh'],
                        'atr_sl_mult': parent1['atr_sl_mult'] if random.random() > 0.5 else parent2['atr_sl_mult'],
                        'atr_tp_mult': parent1['atr_tp_mult'] if random.random() > 0.5 else parent2['atr_tp_mult'],
                    }
                    
                    # Mutation must explore every parameter, not only RSI.
                    if random.random() < 0.1:
                        child['rsi_thresh'] = random.randint(30, 80)
                    if random.random() < 0.1:
                        child['atr_sl_mult'] = round(random.uniform(1.0, 3.0), 2)
                    if random.random() < 0.1:
                        child['atr_tp_mult'] = round(random.uniform(1.5, 5.0), 2)
                        
                    new_generation.append(child)
                    
                population = survivors + new_generation
                
            # Trả về bộ Gen xịn nhất
            best_score, best_genome = scored_population[0]
            logging.info(f"🏆 Tiến hóa hoàn tất! Bộ Gen Vô Địch đạt lợi nhuận {best_score*100:.2f}%: {best_genome}")
            return best_genome
            
        except Exception as e:
            logging.error(f"Lỗi Tiến Hóa: {e}")
            return None
