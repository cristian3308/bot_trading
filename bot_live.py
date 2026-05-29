import time
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import datetime
from typing import Dict, Any, List
from data_loader import fetch_data, feature_engineering, generate_labels, scale_features, generate_synthetic_forex_data
from risk_manager import RiskManager
from model import TradingMLP, ReplayBuffer, online_step, compute_class_weights

class MockBrokerAPI:
    """
    Simulates a live ECN broker connection (like OANDA, Pepperstone or IC Markets)
    providing real-time balance tracking, position executing, and low slippage.
    """
    def __init__(self, initial_balance: float = 10000.0, leverage: float = 30.0):
        self.balance = initial_balance
        self.equity = initial_balance
        self.leverage = leverage
        self.active_position = None # Supports 1 position at a time
        self.trade_history = []
        
    def get_account_details(self) -> Dict[str, Any]:
        return {
            "balance": round(self.balance, 2),
            "equity": round(self.equity, 2),
            "margin_used": round(self.get_margin_used(), 2),
            "free_margin": round(self.equity - self.get_margin_used(), 2)
        }
        
    def get_margin_used(self) -> float:
        if self.active_position is None:
            return 0.0
        # Margin = (Units * Price) / Leverage
        return (self.active_position["units"] * self.active_position["entry_price"]) / self.leverage
        
    def open_position(self, direction: str, price: float, units: int, sl: float, tp: float) -> bool:
        if self.active_position is not None:
            print("Broker Error: Position already active!")
            return False
            
        margin_required = (units * price) / self.leverage
        if margin_required > self.balance:
            print(f"Broker Error: Insufficient funds! Needed {margin_required:.2f}, balance {self.balance:.2f}")
            return False
            
        self.active_position = {
            "direction": direction.upper(),
            "entry_price": price,
            "units": units,
            "stop_loss": sl,
            "take_profit": tp,
            "entry_time": datetime.datetime.now(),
            "pnl": 0.0
        }
        print(f"Broker success: Opened {direction.upper()} of {units} units at {price:.5f} (SL: {sl:.5f}, TP: {tp:.5f})")
        return True
        
    def update_position_state(self, current_high: float, current_low: float, current_close: float) -> Dict[str, Any]:
        """
        Updates the floating Pn&L of the active position and checks if SL or TP are triggered.
        """
        if self.active_position is None:
            return {"status": "NO_POSITION"}
            
        pos = self.active_position
        dir_mult = 1.0 if pos["direction"] == "BUY" else -1.0
        
        # Check if SL triggered (worse-case scenario using Low/High bounds)
        if pos["direction"] == "BUY" and current_low <= pos["stop_loss"]:
            pnl = (pos["stop_loss"] - pos["entry_price"]) * pos["units"]
            self._close_active_position(pos["stop_loss"], pnl, "SL_Triggered")
            return {"status": "CLOSED", "pnl": pnl, "reason": "SL_Triggered"}
            
        elif pos["direction"] == "SELL" and current_high >= pos["stop_loss"]:
            pnl = (pos["entry_price"] - pos["stop_loss"]) * pos["units"]
            self._close_active_position(pos["stop_loss"], pnl, "SL_Triggered")
            return {"status": "CLOSED", "pnl": pnl, "reason": "SL_Triggered"}
            
        # Check if TP triggered
        if pos["direction"] == "BUY" and current_high >= pos["take_profit"]:
            pnl = (pos["take_profit"] - pos["entry_price"]) * pos["units"]
            self._close_active_position(pos["take_profit"], pnl, "TP_Triggered")
            return {"status": "CLOSED", "pnl": pnl, "reason": "TP_Triggered"}
            
        elif pos["direction"] == "SELL" and current_low <= pos["take_profit"]:
            pnl = (pos["entry_price"] - pos["take_profit"]) * pos["units"]
            self._close_active_position(pos["take_profit"], pnl, "TP_Triggered")
            return {"status": "CLOSED", "pnl": pnl, "reason": "TP_Triggered"}
            
        # Update floating PNL
        pos["pnl"] = (current_close - pos["entry_price"]) * pos["units"] * dir_mult
        self.equity = self.balance + pos["pnl"]
        
        return {"status": "ACTIVE", "pnl": pos["pnl"]}
        
    def _close_active_position(self, exit_price: float, pnl: float, reason: str):
        pos = self.active_position
        self.balance += pnl
        self.equity = self.balance
        
        closed_trade = {
            "direction": pos["direction"],
            "entry_price": pos["entry_price"],
            "exit_price": exit_price,
            "units": pos["units"],
            "pnl": round(pnl, 2),
            "reason": reason,
            "entry_time": pos["entry_time"],
            "exit_time": datetime.datetime.now()
        }
        self.trade_history.append(closed_trade)
        self.active_position = None
        print(f"Broker success: Position closed via {reason} with PnL of {pnl:.2f} USD. Account balance: {self.balance:.2f}")

class LiveOnlineTrader:
    """
    Manages a live-reactive trading bot loop with online (incremental) learning,
    experience replay, risk constraints, and status logging.
    """
    def __init__(self, 
                 model: nn.Module, 
                 optimizer: optim.Optimizer,
                 risk_mgr: RiskManager, 
                 broker: MockBrokerAPI,
                 replay_buffer: ReplayBuffer,
                 confidence_threshold: float = 0.60):
        self.model = model
        self.optimizer = optimizer
        self.risk_mgr = risk_mgr
        self.broker = broker
        self.replay_buffer = replay_buffer
        self.confidence_threshold = confidence_threshold
        
        # Loss for online updates
        self.criterion = nn.CrossEntropyLoss()
        
    def run_trading_cycle(self, 
                          current_features: np.ndarray, 
                          bar_data: pd.Series, 
                          actual_future_label: int) -> Dict[str, Any]:
        """
        Executes exactly one live-synchronized iteration:
        1. Query NN for action.
        2. Filter signal & scale risk.
        3. Submit order to Broker.
        4. Manage trailing/triggers.
        5. Learn incrementally on the target resolution.
        """
        out_log = {}
        
        close_price = bar_data["Close"]
        high_price = bar_data["High"]
        low_price = bar_data["Low"]
        atr = bar_data["ATR"]
        ema_diff = bar_data["EMA_Diff"] if "EMA_Diff" in bar_data else 0.0
        
        # 1. Check open position status with Broker first
        pos_update = self.broker.update_position_state(high_price, low_price, close_price)
        out_log["broker_status"] = pos_update["status"]
        if "pnl" in pos_update:
            out_log["pnl"] = pos_update["pnl"]
            
        # 2. Query neural network for decision
        feat_tensor = torch.tensor(current_features, dtype=torch.float32)
        probs = self.model.predict_probs(feat_tensor)
        action_probs = probs[0].numpy()
        signal = int(np.argmax(action_probs)) # 0=Hold, 1=Buy, 2=Sell
        confidence = float(action_probs[signal])
        
        out_log["probs"] = action_probs.tolist()
        out_log["signal"] = signal
        out_log["confidence"] = confidence
        
        # 3. If broker is empty, check entry trigger
        if self.broker.active_position is None:
            if confidence >= self.confidence_threshold:
                if signal == 1: # BUY
                    # Trend filter: EMA20 > EMA50 (ema_diff > 0)
                    if ema_diff > 0:
                        pos = self.risk_mgr.calculate_position(close_price, atr, "BUY")
                        if pos["units"] > 0:
                            self.broker.open_position(
                                direction="BUY",
                                price=close_price,
                                units=pos["units"],
                                sl=pos["stop_loss"],
                                tp=pos["take_profit"]
                            )
                            out_log["order_placed"] = "BUY"
                            
                elif signal == 2: # SELL
                    # Trend filter: EMA20 < EMA50 (ema_diff < 0)
                    if ema_diff < 0:
                        pos = self.risk_mgr.calculate_position(close_price, atr, "SELL")
                        if pos["units"] > 0:
                            self.broker.open_position(
                                direction="SELL",
                                price=close_price,
                                units=pos["units"],
                                sl=pos["stop_loss"],
                                tp=pos["take_profit"]
                            )
                            out_log["order_placed"] = "SELL"
                            
        # 4. Perform an Online Learning step!
        # We learn on the actual future label computed from next bars movements
        online_loss = online_step(
            model=self.model,
            features=current_features,
            label=actual_future_label,
            optimizer=self.optimizer,
            criterion=self.criterion,
            replay_buffer=self.replay_buffer,
            replay_batch_size=16,
            replay_times=1
        )
        out_log["online_loss"] = round(online_loss, 4)
        
        # Synchronize risk manager capital with actual broker balance
        self.risk_mgr.set_capital(self.broker.balance)
        
        return out_log

if __name__ == "__main__":
    # Smoke testing simulated live trading
    print("Smoking test live bot online updates...")
    
    # 1. Load sample mock stream
    df = fetch_data(symbol="EURUSD=X", period="5d", interval="5m")
    df = feature_engineering(df)
    labels = generate_labels(df, lookahead_bars=15, pip_threshold=0.0010)
    df["Label"] = labels
    scaled, names = scale_features(df)
    
    # 2. Setup modules
    model = TradingMLP(input_dim=len(names))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    risk_mgr = RiskManager(initial_capital=10000.0)
    broker = MockBrokerAPI(initial_balance=10000.0)
    buffer = ReplayBuffer(capacity=500)
    
    trader = LiveOnlineTrader(
        model=model,
        optimizer=optimizer,
        risk_mgr=risk_mgr,
        broker=broker,
        replay_buffer=buffer,
        confidence_threshold=0.55
    )
    
    # Run cycle on 10 ticks/bars
    for i in range(10):
        bar_data = df.iloc[i]
        feats = scaled[i]
        lbl = int(df["Label"].iloc[i])
        
        log = trader.run_trading_cycle(feats, bar_data, lbl)
        print(f"Bar {i:02d} | Signal: {log['signal']} (Conf: {log['confidence']:.2%}) | Online Loss: {log['online_loss']} | Broker Status: {log['broker_status']}")
        
    print("\nAccount final details:")
    print(trader.broker.get_account_details())
    print("\nLive trading loop passes smoke test successfully!")
