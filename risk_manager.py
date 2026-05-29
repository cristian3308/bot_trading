import numpy as np
from typing import Dict, Any, Tuple

class RiskManager:
    """
    Manages capital, computes position sizes (lot sizes) based on ATR and capital risk,
    and calculates dynamic stop-loss (SL) and take-profit (TP) levels.
    """
    def __init__(self, 
                 initial_capital: float = 10000.0, 
                 max_risk_pct: float = 0.015, 
                 atr_multiplier: float = 1.5, 
                 risk_reward_ratio: float = 2.0,
                 leverage: float = 30.0,
                 contract_size: int = 100000, # 1 Standard Lot = 100,000 units
                 min_contract_units: int = 1000 # 1 Micro Lot = 1000 units minimum
                 ):
        self.capital = initial_capital
        self.max_risk_pct = max_risk_pct
        self.atr_multiplier = atr_multiplier
        self.risk_reward_ratio = risk_reward_ratio
        self.leverage = leverage
        self.contract_size = contract_size
        self.min_contract_units = min_contract_units

    def set_capital(self, capital: float):
        self.capital = capital

    def update_capital_after_trade(self, pnl: float):
        self.capital += pnl
        if self.capital < 0:
            self.capital = 0.0

    def calculate_position(self, 
                               entry_price: float, 
                               atr: float, 
                               direction: str, 
                               fibo_target_price: float = None) -> Dict[str, Any]:
        """
        Calculates position size and SL/TP prices.
        
        Args:
            entry_price: current close price.
            atr: current ATR (14) indicating market volatility.
            direction: 'BUY' (long) or 'SELL' (short).
            fibo_target_price: optional target price from Fibonacci levels.
            
        Returns:
            Dict containing:
                - units: base currency units (integer)
                - lots: number of standard contract lots (float)
                - risk_amount: USD amount risked
                - stop_loss: absolute price level for stop-loss
                - take_profit: absolute price level for take-profit
                - estimated_margin: margin required for this trade
        """
        if self.capital <= 0:
            return {"units": 0, "lots": 0.0, "risk_amount": 0.0, "stop_loss": 0.0, "take_profit": 0.0, "estimated_margin": 0.0}

        # 1. Total dollar amount we are willing to risk in this trade
        risk_amount = self.capital * self.max_risk_pct
        
        # 2. Stop-loss distance in price units
        sl_distance = max(atr * self.atr_multiplier, 0.0005) # Minimum SL of 5 pips to prevent super tight stops on very low ATR
        
        # Calculate SL Price
        if direction.upper() == 'BUY':
            stop_loss = entry_price - sl_distance
        elif direction.upper() == 'SELL':
            stop_loss = entry_price + sl_distance
        else:
            raise ValueError(f"Invalid direction: {direction}")
            
        # 3. Position Size in Units
        # Risk = Unit_Count * Price_Distance_SL
        units = risk_amount / sl_distance
        
        # 4. Leverage limit check
        # Margin required = (Units * entry_price) / Leverage
        # We must verify we don't exceed our maximum leverage limit.
        max_allowed_units = (self.capital * self.leverage) / entry_price
        
        if units > max_allowed_units:
            # Over-leveraged: Cap position size to maximum leverage
            units = max_allowed_units
            
        # Round the units to the nearest micro lot (min_contract_units)
        units = int(units // self.min_contract_units) * self.min_contract_units
        
        # If units fall below the minimum trade size, we cannot place the trade
        if units < self.min_contract_units:
            return {
                "units": 0,
                "lots": 0.0,
                "risk_amount": 0.0,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "estimated_margin": 0.0
            }
            
        # standard lots count (float)
        lots = units / self.contract_size
        
        # Recalculate exact risk dollar amount based on rounded units
        actual_risk_amount = units * sl_distance
        
        # 5. Take-profit calculation
        if fibo_target_price is not None:
            # Check if Fibonacci target is in the correct direction and offers at least 1:1 risk-reward
            tp_dist_fibo = abs(fibo_target_price - entry_price)
            if direction.upper() == 'BUY' and fibo_target_price > entry_price and tp_dist_fibo >= sl_distance:
                take_profit = fibo_target_price
            elif direction.upper() == 'SELL' and fibo_target_price < entry_price and tp_dist_fibo >= sl_distance:
                take_profit = fibo_target_price
            else:
                # Fallback to standard risk-reward ratio
                tp_distance = sl_distance * self.risk_reward_ratio
                take_profit = entry_price + tp_distance if direction.upper() == 'BUY' else entry_price - tp_distance
        else:
            # Standard risk-reward ratio
            tp_distance = sl_distance * self.risk_reward_ratio
            take_profit = entry_price + tp_distance if direction.upper() == 'BUY' else entry_price - tp_distance

        estimated_margin = (units * entry_price) / self.leverage
        
        return {
            "units": units,
            "lots": round(lots, 3),
            "risk_amount": round(actual_risk_amount, 2),
            "stop_loss": round(stop_loss, 5),
            "take_profit": round(take_profit, 5),
            "estimated_margin": round(estimated_margin, 2)
        }

if __name__ == "__main__":
    # Smoke testing risk calculations
    rm = RiskManager(initial_capital=10000.0, max_risk_pct=0.015, leverage=30.0)
    
    # Let's say entry price EUR/USD is 1.0850, and ATR is 12 pips (0.0012)
    entry = 1.0850
    atr = 0.0012
    
    print("--- BUY Position Sizing ---")
    pos_buy = rm.calculate_position(entry, atr, "BUY")
    for k, v in pos_buy.items():
        print(f"  {k}: {v}")
        
    print("\n--- SELL Position Sizing ---")
    pos_sell = rm.calculate_position(entry, atr, "SELL")
    for k, v in pos_sell.items():
        print(f"  {k}: {v}")

    print("\n--- Fibonacci Level Check BUY ---")
    # Say we enter buy at 1.0850, and fibo target is 1.0920 (which is above entry)
    pos_fibo = rm.calculate_position(entry, atr, "BUY", fibo_target_price=1.0920)
    print(f"  SL: {pos_fibo['stop_loss']} | TP (Fibo): {pos_fibo['take_profit']}")
    
    print("\nRiskManager smoke test completed successfully!")
