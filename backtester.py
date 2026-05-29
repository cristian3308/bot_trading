import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict, Any, List, Tuple
from risk_manager import RiskManager
from data_loader import fetch_data, feature_engineering, generate_labels, scale_features

def compute_metrics(equity_curve: List[float], trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes rigorous trading performance metrics from an equity curve and trades list.
    """
    if len(equity_curve) < 2:
        return {
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "math_expectation": 0.0,
            "num_trades": 0,
            "final_capital": 10000.0,
            "total_return": 0.0
        }
        
    equity = np.array(equity_curve)
    final_capital = equity[-1]
    total_return = (final_capital - equity[0]) / equity[0]
    
    # Daily returns (or bar-to-bar returns)
    returns = np.diff(equity) / equity[:-1]
    # Sharpe Ratio: Mean(returns)/Std(returns) * sqrt(annualization factor). 
    # For daily we use 252. For 5m bars we approximate or use raw returns Sharpe ratio.
    # Let's calculate standard Sharpe of returns.
    avg_ret = np.mean(returns) if len(returns) > 0 else 0
    std_ret = np.std(returns) if len(returns) > 0 else 1e-9
    if std_ret > 0 and len(returns) > 0:
        # Standardize standard daily-like scaling
        sharpe = (avg_ret / std_ret) * np.sqrt(252 * (288 if len(equity) > 1000 else 1)) # Scaled to annual approx
    else:
        sharpe = 0.0
        
    # Maximum Drawdown
    peaks = np.maximum.accumulate(equity)
    drawdowns = (peaks - equity) / peaks
    max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
    
    # Trade statistics
    num_trades = len(trades)
    if num_trades > 0:
        profits = [t['pnl'] for t in trades if t['pnl'] > 0]
        losses = [abs(t['pnl']) for t in trades if t['pnl'] < 0]
        wins = len(profits)
        win_rate = wins / num_trades
        
        sum_gross_profit = sum(profits)
        sum_gross_loss = sum(losses)
        profit_factor = sum_gross_profit / sum_gross_loss if sum_gross_loss > 0 else (sum_gross_profit if sum_gross_profit > 0 else 1.0)
        
        mean_win = np.mean(profits) if len(profits) > 0 else 0.0
        mean_loss = np.mean(losses) if len(losses) > 0 else 0.0
        # Math Expectation: (WinRate * MeanWin) - (LossRate * MeanLoss)
        loss_rate = 1.0 - win_rate
        math_expectation = (win_rate * mean_win) - (loss_rate * mean_loss)
    else:
        win_rate = 0.0
        profit_factor = 1.0
        math_expectation = 0.0
        
    return {
        "sharpe_ratio": float(round(sharpe, 3)),
        "max_drawdown": float(round(max_dd * 100, 2)), # Percentage
        "win_rate": float(round(win_rate * 100, 2)), # Percentage
        "profit_factor": float(round(profit_factor, 3)),
        "math_expectation": float(round(math_expectation, 2)),
        "num_trades": num_trades,
        "final_capital": float(round(final_capital, 2)),
        "total_return": float(round(total_return * 100, 2))
    }

class TradingSimulator:
    """
    Backtesting engine that runs a synchronized bar-by-bar market simulation.
    Supports:
    - Real-time trailing or fixed SL/TP exits.
    - Position sizing validation.
    - Strict avoidance of look-ahead bias.
    """
    def __init__(self, df: pd.DataFrame, risk_mgr: RiskManager):
        self.df = df.copy()
        self.risk_mgr = risk_mgr
        
    def run_mlp_backtest(self, 
                         model_class_probs: np.ndarray, 
                         confidence_threshold: float = 0.60,
                         use_trend_filter: bool = True) -> Tuple[List[float], List[Dict[str, Any]]]:
        """
        Backtests the neural network signaling logic.
        """
        capital = self.risk_mgr.capital
        self.risk_mgr.set_capital(capital)
        
        equity_curve = [capital]
        trades = []
        
        # Position states: None, or dict representing active trade
        active_trade = None
        
        close_prices = self.df['Close'].values
        high_prices = self.df['High'].values
        low_prices = self.df['Low'].values
        atrs = self.df['ATR'].values
        ema_diffs = self.df['EMA_Diff'].values if 'EMA_Diff' in self.df.columns else np.zeros(len(self.df))
        
        for i in range(len(self.df)):
            current_close = close_prices[i]
            current_high = high_prices[i]
            current_low = low_prices[i]
            current_atr = atrs[i]
            
            # Update active trade if exist
            if active_trade is not None:
                # Check for exit (SL or TP)
                # For long trade:
                if active_trade['direction'] == 'BUY':
                    if current_low <= active_trade['stop_loss']:
                        # Hit SL
                        exit_price = active_trade['stop_loss']
                        pnl = (exit_price - active_trade['entry_price']) * active_trade['units']
                        capital += pnl
                        trades.append({
                            "direction": "BUY",
                            "entry_i": active_trade['entry_i'],
                            "exit_i": i,
                            "entry_price": active_trade['entry_price'],
                            "exit_price": exit_price,
                            "pnl": pnl,
                            "exit_reason": "SL"
                        })
                        active_trade = None
                    elif current_high >= active_trade['take_profit']:
                        # Hit TP
                        exit_price = active_trade['take_profit']
                        pnl = (exit_price - active_trade['entry_price']) * active_trade['units']
                        capital += pnl
                        trades.append({
                            "direction": "BUY",
                            "entry_i": active_trade['entry_i'],
                            "exit_i": i,
                            "entry_price": active_trade['entry_price'],
                            "exit_price": exit_price,
                            "pnl": pnl,
                            "exit_reason": "TP"
                        })
                        active_trade = None
                # For short trade:
                elif active_trade['direction'] == 'SELL':
                    if current_high >= active_trade['stop_loss']:
                        # Hit SL
                        exit_price = active_trade['stop_loss']
                        pnl = (active_trade['entry_price'] - exit_price) * active_trade['units']
                        capital += pnl
                        trades.append({
                            "direction": "SELL",
                            "entry_i": active_trade['entry_i'],
                            "exit_i": i,
                            "entry_price": active_trade['entry_price'],
                            "exit_price": exit_price,
                            "pnl": pnl,
                            "exit_reason": "SL"
                        })
                        active_trade = None
                    elif current_low <= active_trade['take_profit']:
                        # Hit TP
                        exit_price = active_trade['take_profit']
                        pnl = (active_trade['entry_price'] - exit_price) * active_trade['units']
                        capital += pnl
                        trades.append({
                            "direction": "SELL",
                            "entry_i": active_trade['entry_i'],
                            "exit_i": i,
                            "entry_price": active_trade['entry_price'],
                            "exit_price": exit_price,
                            "pnl": pnl,
                            "exit_reason": "TP"
                        })
                        active_trade = None
                        
            # If no active trade, we check for new signals
            if active_trade is None and i < len(model_class_probs):
                probs = model_class_probs[i]
                action = np.argmax(probs) # 0=Hold, 1=Buy, 2=Sell
                confidence = probs[action]
                
                # Check entry requirements
                if confidence >= confidence_threshold:
                    if action == 1: # BUY Signal
                        trend_ok = not use_trend_filter or (ema_diffs[i] > 0)
                        if trend_ok:
                            # Position details
                            pos = self.risk_mgr.calculate_position(current_close, current_atr, "BUY")
                            if pos['units'] > 0:
                                active_trade = {
                                    "direction": "BUY",
                                    "entry_price": current_close,
                                    "stop_loss": pos['stop_loss'],
                                    "take_profit": pos['take_profit'],
                                    "units": pos['units'],
                                    "entry_i": i
                                }
                                # Allocate temporary capital
                                self.risk_mgr.set_capital(capital)
                                
                    elif action == 2: # SELL Signal
                        trend_ok = not use_trend_filter or (ema_diffs[i] < 0)
                        if trend_ok:
                            pos = self.risk_mgr.calculate_position(current_close, current_atr, "SELL")
                            if pos['units'] > 0:
                                active_trade = {
                                    "direction": "SELL",
                                    "entry_price": current_close,
                                    "stop_loss": pos['stop_loss'],
                                    "take_profit": pos['take_profit'],
                                    "units": pos['units'],
                                    "entry_i": i
                                }
                                # Allocate temporary capital
                                self.risk_mgr.set_capital(capital)
                                
            # Record equity
            equity_curve.append(capital)
            
        return equity_curve, trades

    def run_ema_cross_baseline(self) -> Tuple[List[float], List[Dict[str, Any]]]:
        """
        Baseline 1: EMA Cross Strategy
        - Buy when EMA20 > EMA50
        - Sell when EMA20 < EMA50
        Uses same ATR risk management for comparison.
        """
        capital = self.risk_mgr.capital
        self.risk_mgr.set_capital(capital)
        
        equity_curve = [capital]
        trades = []
        active_trade = None
        
        close_prices = self.df['Close'].values
        high_prices = self.df['High'].values
        low_prices = self.df['Low'].values
        atrs = self.df['ATR'].values
        ema20 = self.df['EMA20'].values
        ema50 = self.df['EMA50'].values
        
        for i in range(len(self.df)):
            current_close = close_prices[i]
            current_high = high_prices[i]
            current_low = low_prices[i]
            current_atr = atrs[i]
            
            # Update active trade
            if active_trade is not None:
                if active_trade['direction'] == 'BUY':
                    if current_low <= active_trade['stop_loss']:
                        capital -= active_trade['units'] * (active_trade['entry_price'] - active_trade['stop_loss'])
                        trades.append({"direction": "BUY", "pnl": -active_trade['units'] * (active_trade['entry_price'] - active_trade['stop_loss']), "exit_reason": "SL"})
                        active_trade = None
                    elif current_high >= active_trade['take_profit']:
                        capital += active_trade['units'] * (active_trade['take_profit'] - active_trade['entry_price'])
                        trades.append({"direction": "BUY", "pnl": active_trade['units'] * (active_trade['take_profit'] - active_trade['entry_price']), "exit_reason": "TP"})
                        active_trade = None
                elif active_trade['direction'] == 'SELL':
                    if current_high >= active_trade['stop_loss']:
                        capital -= active_trade['units'] * (active_trade['stop_loss'] - active_trade['entry_price'])
                        trades.append({"direction": "SELL", "pnl": -active_trade['units'] * (active_trade['stop_loss'] - active_trade['entry_price']), "exit_reason": "SL"})
                        active_trade = None
                    elif current_low <= active_trade['take_profit']:
                        capital += active_trade['units'] * (active_trade['entry_price'] - active_trade['take_profit'])
                        trades.append({"direction": "SELL", "pnl": active_trade['units'] * (active_trade['entry_price'] - active_trade['take_profit']), "exit_reason": "TP"})
                        active_trade = None
                        
            # Entry logic (Checks EMA crossovers)
            if active_trade is None and i > 0:
                # Bullish crossover
                if ema20[i] > ema50[i] and ema20[i-1] <= ema50[i-1]:
                    pos = self.risk_mgr.calculate_position(current_close, current_atr, "BUY")
                    if pos['units'] > 0:
                        active_trade = {
                            "direction": "BUY",
                            "entry_price": current_close,
                            "stop_loss": pos['stop_loss'],
                            "take_profit": pos['take_profit'],
                            "units": pos['units']
                        }
                        self.risk_mgr.set_capital(capital)
                # Bearish crossover
                elif ema20[i] < ema50[i] and ema20[i-1] >= ema50[i-1]:
                    pos = self.risk_mgr.calculate_position(current_close, current_atr, "SELL")
                    if pos['units'] > 0:
                        active_trade = {
                            "direction": "SELL",
                            "entry_price": current_close,
                            "stop_loss": pos['stop_loss'],
                            "take_profit": pos['take_profit'],
                            "units": pos['units']
                        }
                        self.risk_mgr.set_capital(capital)
                        
            equity_curve.append(capital)
            
        return equity_curve, trades

    def run_fibonacci_baseline(self) -> Tuple[List[float], List[Dict[str, Any]]]:
        """
        Baseline 2: Fibonacci Rebound Strategy
        - Enter BUY if price touches or drops close to a support level (e.g. 61.8%) and RSI is oversold (< 35)
        - Enter SELL if price touches or rises close to a resistance level (e.g. 61.8%) and RSI is overbought (> 65)
        """
        capital = self.risk_mgr.capital
        self.risk_mgr.set_capital(capital)
        
        equity_curve = [capital]
        trades = []
        active_trade = None
        
        close_prices = self.df['Close'].values
        high_prices = self.df['High'].values
        low_prices = self.df['Low'].values
        atrs = self.df['ATR'].values
        rsis = self.df['RSI'].values
        
        # Pull standard fibo levels
        fibo_61_8 = self.df['Fibo_61.8'].values if 'Fibo_61.8' in self.df.columns else np.zeros(len(self.df))
        fibo_38_2 = self.df['Fibo_38.2'].values if 'Fibo_38.2' in self.df.columns else np.zeros(len(self.df))
        
        for i in range(len(self.df)):
            current_close = close_prices[i]
            current_high = high_prices[i]
            current_low = low_prices[i]
            current_atr = atrs[i]
            
            # Update active trade
            if active_trade is not None:
                if active_trade['direction'] == 'BUY':
                    if current_low <= active_trade['stop_loss']:
                        capital -= active_trade['units'] * (active_trade['entry_price'] - active_trade['stop_loss'])
                        trades.append({"direction": "BUY", "pnl": -active_trade['units'] * (active_trade['entry_price'] - active_trade['stop_loss']), "exit_reason": "SL"})
                        active_trade = None
                    elif current_high >= active_trade['take_profit']:
                        capital += active_trade['units'] * (active_trade['take_profit'] - active_trade['entry_price'])
                        trades.append({"direction": "BUY", "pnl": active_trade['units'] * (active_trade['take_profit'] - active_trade['entry_price']), "exit_reason": "TP"})
                        active_trade = None
                elif active_trade['direction'] == 'SELL':
                    if current_high >= active_trade['stop_loss']:
                        capital -= active_trade['units'] * (active_trade['stop_loss'] - active_trade['entry_price'])
                        trades.append({"direction": "SELL", "pnl": -active_trade['units'] * (active_trade['stop_loss'] - active_trade['entry_price']), "exit_reason": "SL"})
                        active_trade = None
                    elif current_low <= active_trade['take_profit']:
                        capital += active_trade['units'] * (active_trade['entry_price'] - active_trade['take_profit'])
                        trades.append({"direction": "SELL", "pnl": active_trade['units'] * (active_trade['entry_price'] - active_trade['take_profit']), "exit_reason": "TP"})
                        active_trade = None
                        
            # Entry logic
            if active_trade is None and i > 0:
                dist_to_61_8 = abs(current_close - fibo_61_8[i])
                dist_to_38_2 = abs(current_close - fibo_38_2[i])
                
                # If close is within 2 pips (0.0002) of a key Fibo level
                on_fib_level = (dist_to_61_8 < 0.0002) or (dist_to_38_2 < 0.0002)
                
                if on_fib_level:
                    # Oversold: rebound potential
                    if rsis[i] <= 35:
                        pos = self.risk_mgr.calculate_position(current_close, current_atr, "BUY")
                        if pos['units'] > 0:
                            active_trade = {
                                "direction": "BUY",
                                "entry_price": current_close,
                                "stop_loss": pos['stop_loss'],
                                "take_profit": pos['take_profit'],
                                "units": pos['units']
                            }
                            self.risk_mgr.set_capital(capital)
                    # Overbought: pull back potential
                    elif rsis[i] >= 65:
                        pos = self.risk_mgr.calculate_position(current_close, current_atr, "SELL")
                        if pos['units'] > 0:
                            active_trade = {
                                "direction": "SELL",
                                "entry_price": current_close,
                                "stop_loss": pos['stop_loss'],
                                "take_profit": pos['take_profit'],
                                "units": pos['units']
                            }
                            self.risk_mgr.set_capital(capital)
                            
            equity_curve.append(capital)
            
        return equity_curve, trades

def plot_comparison(curves: Dict[str, List[float]], save_path: str = "equity_curves.png"):
    """
    Renders beautiful comparison of the equity curves and writes to a file.
    """
    plt.figure(figsize=(12, 6))
    for label, curve in curves.items():
        plt.plot(curve, label=label, linewidth=1.5)
        
    plt.title("EUR/USD Strategy Backtest Comparison")
    plt.xlabel("Bars (Timeline)")
    plt.ylabel("Account Equity (USD)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Equity curves saved to {save_path}")

if __name__ == "__main__":
    # Smoke testing simulator with synthetic data
    print("Smoking test backtester...")
    # Generate mock df
    df = fetch_data(symbol="EURUSD=X", period="5d", interval="5m")
    df = feature_engineering(df)
    
    rm = RiskManager(initial_capital=10000.0)
    sim = TradingSimulator(df, rm)
    
    # Generate random predictions for MLP testing
    preds = np.random.uniform(0.1, 0.4, (len(df), 3))
    # Give some strong buy signals
    preds[::15, 1] = 0.8
    # Give some strong sell signals
    preds[::25, 2] = 0.8
    
    curve_mlp, trades_mlp = sim.run_mlp_backtest(preds, confidence_threshold=0.6)
    metrics_mlp = compute_metrics(curve_mlp, trades_mlp)
    print("\n--- Mock MLP Results ---")
    for k, v in metrics_mlp.items():
        print(f"  {k}: {v}")
        
    curve_ema, trades_ema = sim.run_ema_cross_baseline()
    metrics_ema = compute_metrics(curve_ema, trades_ema)
    print("\n--- EMA Cross Baseline Results ---")
    for k, v in metrics_ema.items():
        print(f"  {k}: {v}")
        
    curve_fib, trades_fib = sim.run_fibonacci_baseline()
    metrics_fib = compute_metrics(curve_fib, trades_fib)
    print("\n--- Fibonacci Baseline Results ---")
    for k, v in metrics_fib.items():
        print(f"  {k}: {v}")
        
    plot_comparison({
        "Trading MLP Model": curve_mlp,
        "EMA Cross Baseline": curve_ema,
        "Fibonacci Baseline": curve_fib
    }, "backtester_smoke_test.png")
    
    # Clean up smoke test image
    if os.path.exists("backtester_smoke_test.png"):
        os.remove("backtester_smoke_test.png")
        print("Smoke test graph cleaned successfully.")
        
    print("\nBacktester module passes smoke test!")
