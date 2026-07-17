import pandas as pd
import random
import logging
from ta.trend import MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange

class GeneticEvolutionEngine:
    def __init__(self, exchange, symbol, population_size=50, generations=5):
        self.exchange = exchange
        self.symbol = symbol
        self.population_size = population_size
        self.generations = generations
        
    def generate_random_genome(self):
        return {
            'rsi_thresh': random.randint(30, 80),
            'atr_sl_mult': round(random.uniform(1.0, 3.0), 2),
            'atr_tp_mult': round(random.uniform(1.5, 5.0), 2),
            'kelly_cap': round(random.uniform(0.5, 2.0), 2)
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
            
            if not in_position:
                macd_cross_up = prev['MACD_line'] <= prev['MACD_signal'] and curr['MACD_line'] > curr['MACD_signal']
                if macd_cross_up and curr['RSI'] < rsi_thresh:
                    in_position = True
                    entry_price = next_candle['open']
                    sl_price = entry_price - (atr_sl_mult * curr['ATR'])
                    tp_price = entry_price + (atr_tp_mult * curr['ATR']) 
            else:
                if next_candle['low'] <= sl_price:
                    profit_pct -= (entry_price - sl_price) / entry_price
                    in_position = False
                elif next_candle['high'] >= tp_price:
                    profit_pct += (tp_price - entry_price) / entry_price
                    in_position = False
                    
        return profit_pct

    def run_evolution(self):
        logging.info(f"🧬 Khởi động Máy Tiến Hóa Darwin (Genetic Algorithm) cho {self.symbol}")
        try:
            bars = self.exchange.fetch_ohlcv(self.symbol, '5m', limit=1000)
            df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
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
                survivors = [x[1] for x in scored_population[:self.population_size//2]]
                
                # Sinh sản & Đột biến (Crossover & Mutation)
                new_generation = []
                while len(new_generation) < self.population_size // 2:
                    parent1 = random.choice(survivors)
                    parent2 = random.choice(survivors)
                    
                    child = {
                        'rsi_thresh': parent1['rsi_thresh'] if random.random() > 0.5 else parent2['rsi_thresh'],
                        'atr_sl_mult': parent1['atr_sl_mult'] if random.random() > 0.5 else parent2['atr_sl_mult'],
                        'atr_tp_mult': parent1['atr_tp_mult'] if random.random() > 0.5 else parent2['atr_tp_mult'],
                        'kelly_cap': parent1['kelly_cap'] if random.random() > 0.5 else parent2['kelly_cap']
                    }
                    
                    # Đột biến ngẫu nhiên 10%
                    if random.random() < 0.1:
                        child['rsi_thresh'] = random.randint(30, 80)
                        
                    new_generation.append(child)
                    
                population = survivors + new_generation
                
            # Trả về bộ Gen xịn nhất
            best_score, best_genome = scored_population[0]
            logging.info(f"🏆 Tiến hóa hoàn tất! Bộ Gen Vô Địch đạt lợi nhuận {best_score*100:.2f}%: {best_genome}")
            return best_genome
            
        except Exception as e:
            logging.error(f"Lỗi Tiến Hóa: {e}")
            return None
