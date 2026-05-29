import os
import argparse
import torch
import torch.optim as optim
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

from data_loader import fetch_data, feature_engineering, generate_labels, scale_features
from model import TradingMLP, train_offline, ReplayBuffer
from risk_manager import RiskManager
from backtester import TradingSimulator, compute_metrics, plot_comparison
from bot_live import MockBrokerAPI, LiveOnlineTrader

def print_banner():
    print("""
========================================================================
             EUR/USD NEURAL NETWORK TRADING BOT WITH ONLINE LEARNING
========================================================================
    * High-Frequency Indicators: EMA 20/50, RSI 14, MACD, Fibonacci
    * Deep MLP Architecture with Dropout & LayerNorm
    * Continuous Online/Incremental Learning via Experience Replay
    * Dynamic ATR-based Risk Sizing & Safe Leverage Constraints
========================================================================
""")

def run_pipeline(period: str = "60d", 
                 interval: str = "5m", 
                 initial_capital: float = 10000.0,
                 risk_pct: float = 0.015,
                 confidence_threshold: float = 0.60,
                 epochs: int = 40):
    
    print_banner()
    
    # -------------------------------------------------------------
    # 1. LOAD & TRAIN (OFFLINE PREPLAY)
    # -------------------------------------------------------------
    print(">>> Phase 1: Downloading & Engineering EUR/USD Technical Data...")
    raw_df = fetch_data(symbol="EURUSD=X", period=period, interval=interval)
    df = feature_engineering(raw_df)
    
    # Labeling (Lookahead 15 bars, threshold = 10 pips / 0.0010)
    print("Generating triple-barrier labeling (lookahead = 15 bars, threshold = 10 pips)...")
    labels = generate_labels(df, lookahead_bars=15, pip_threshold=0.0010)
    df['Label'] = labels
    
    # Scale features
    X, feature_names = scale_features(df)
    y = df['Label'].values
    
    # Split into Train (70%), Val (15%), Test (15%)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    
    df_test = df.iloc[val_end:].copy()
    
    print(f"\nDataset size: {n} bars")
    print(f"  Training set   (70%): {len(X_train)} bars")
    print(f"  Validation set (15%): {len(X_val)} bars")
    print(f"  Test/Mock-Live (15%): {len(X_test)} bars")
    
    print("\nTraining MLP Neural Network Offline...")
    model = TradingMLP(input_dim=len(feature_names))
    
    # Offline train
    train_offline(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-4
    )
    
    # -------------------------------------------------------------
    # 2. RUN BACKTEST ON TEST PORTION (UNSEEN HISTORICAL DATA)
    # -------------------------------------------------------------
    print("\n>>> Phase 2: Backtesting on Unseen Test Dataset...")
    # Get model predicted probabilities on the test set
    test_tensor = torch.tensor(X_test, dtype=torch.float32)
    model_probs = model.predict_probs(test_tensor).numpy()
    
    # Initialize Risk Manager
    risk_mgr = RiskManager(initial_capital=initial_capital, max_risk_pct=risk_pct)
    simulator = TradingSimulator(df_test, risk_mgr)
    
    # Run backtests
    print(f"Running MLP Model strategy (threshold = {confidence_threshold:.2%})...")
    curve_mlp, trades_mlp = simulator.run_mlp_backtest(model_probs, confidence_threshold=confidence_threshold)
    metrics_mlp = compute_metrics(curve_mlp, trades_mlp)
    
    print("Running EMA Cross Baseline...")
    curve_ema, trades_ema = simulator.run_ema_cross_baseline()
    metrics_ema = compute_metrics(curve_ema, trades_ema)
    
    print("Running Fibonacci Rebound Baseline...")
    curve_fib, trades_fib = simulator.run_fibonacci_baseline()
    metrics_fib = compute_metrics(curve_fib, trades_fib)
    
    # Create final comparative dataframe
    results_df = pd.DataFrame({
        "Metric": [
            "Total Return (%)", 
            "Max Drawdown (%)", 
            "Sharpe Ratio", 
            "Win Rate (%)", 
            "Profit Factor", 
            "Math Expectation (USD)", 
            "Number of Trades", 
            "Final Balance (USD)"
        ],
        "Trading MLP Model": [
            f"{metrics_mlp['total_return']}%",
            f"{metrics_mlp['max_drawdown']}%",
            metrics_mlp['sharpe_ratio'],
            f"{metrics_mlp['win_rate']}%",
            metrics_mlp['profit_factor'],
            f"${metrics_mlp['math_expectation']}",
            metrics_mlp['num_trades'],
            f"${metrics_mlp['final_capital']}"
        ],
        "EMA Cross Baseline": [
            f"{metrics_ema['total_return']}%",
            f"{metrics_ema['max_drawdown']}%",
            metrics_ema['sharpe_ratio'],
            f"{metrics_ema['win_rate']}%",
            metrics_ema['profit_factor'],
            f"${metrics_ema['math_expectation']}",
            metrics_ema['num_trades'],
            f"${metrics_ema['final_capital']}"
        ],
        "Fibonacci Support/Res": [
            f"{metrics_fib['total_return']}%",
            f"{metrics_fib['max_drawdown']}%",
            metrics_fib['sharpe_ratio'],
            f"{metrics_fib['win_rate']}%",
            metrics_fib['profit_factor'],
            f"${metrics_fib['math_expectation']}",
            metrics_fib['num_trades'],
            f"${metrics_fib['final_capital']}"
        ]
    })
    
    print("\n---------------- BACKTEST PERFORMANCE MATRIX ----------------")
    print(results_df.to_string(index=False))
    print("-------------------------------------------------------------")
    
    # Render and save comparative plot
    plot_comparison({
        "Neural Trading MLP Model": curve_mlp,
        "EMA Crossover Baseline": curve_ema,
        "Fibonacci Rebound Baseline": curve_fib
    }, "equity_comparison.png")
    
    # -------------------------------------------------------------
    # 3. RUN SIMULATED LIVE TRADING / ONLINE LEARNING CYCLE
    # -------------------------------------------------------------
    print("\n>>> Phase 3: Launching Simulated Live Trading with Online updates...")
    print("Initializing Mock ECN Broker & Replay Buffer (Online Memory Conservator)...")
    
    # Setup for Live loop
    live_broker = MockBrokerAPI(initial_balance=initial_capital)
    live_risk = RiskManager(initial_capital=initial_capital, max_risk_pct=risk_pct)
    live_buffer = ReplayBuffer(capacity=1000)
    
    # Setup model, optimizer for live learning
    # Clone the pre-trained weights for our live trading instance
    live_model = TradingMLP(input_dim=len(feature_names))
    live_model.load_state_dict(model.state_dict())
    
    # Low learning rate for incremental online updates to avoid weight disruption
    live_optimizer = optim.Adam(live_model.parameters(), lr=5e-4) 
    
    trader = LiveOnlineTrader(
        model=live_model,
        optimizer=live_optimizer,
        risk_mgr=live_risk,
        broker=live_broker,
        replay_buffer=live_buffer,
        confidence_threshold=confidence_threshold
    )
    
    # Stream the last 150 bars from the test dataset one-by-one
    sample_size = min(150, len(X_test))
    print(f"Streaming the last {sample_size} consecutive bars of the historical dataset in real-time...")
    
    for i in range(len(X_test) - sample_size, len(X_test)):
        bar_data = df_test.iloc[i - (len(X_test) - sample_size)]
        current_features = X_test[i]
        label = int(y_test[i])
        
        cycle_log = trader.run_trading_cycle(current_features, bar_data, label)
        
        # Display feedback every 15 bars
        if i % 15 == 0:
            acct = live_broker.get_account_details()
            print(f"[{bar_data.name}] Balance: ${acct['balance']} | Equity: ${acct['equity']} | Online Loss: {cycle_log['online_loss']} | Active Trade: {cycle_log['broker_status']}")
            
    print("\nLive simulation completed!")
    final_details = live_broker.get_account_details()
    print("-------------------------------------------------------------")
    print(f"Final Balance: ${final_details['balance']}")
    print(f"Final Account Equity: ${final_details['equity']}")
    print(f"Total Completed Trades: {len(live_broker.trade_history)}")
    print("-------------------------------------------------------------")
    
    print("\nWorkflow completed successfully. Verification artifacts created.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EUR/USD Trading Bot Engine")
    parser.add_argument("--period", type=str, default="60d", help="Historical data window (e.g. 60d, 1y)")
    parser.add_argument("--interval", type=str, default="1h", help="Vela granularity (choose 5m, 15m, 1h, 1d)")
    parser.add_argument("--risk", type=float, default=0.015, help="Risk percentage per trade (0.015 = 1.5%)")
    parser.add_argument("--threshold", type=float, default=0.60, help="Neural network trigger confidence threshold")
    parser.add_argument("--epochs", type=int, default=30, help="Offline training epochs")
    
    args = parser.parse_args()
    
    run_pipeline(
        period=args.period,
        interval=args.interval,
        risk_pct=args.risk,
        confidence_threshold=args.threshold,
        epochs=args.epochs
    )
