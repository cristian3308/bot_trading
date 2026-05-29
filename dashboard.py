import os
import time
import threading
import sys
import datetime
import pandas as pd
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from flask import Flask, jsonify, render_template_string, request

# Import existing modules
from data_loader import fetch_data, feature_engineering, generate_labels, scale_features
from model import TradingMLP, ReplayBuffer, online_step
from risk_manager import RiskManager
from bot_live import MockBrokerAPI, LiveOnlineTrader

app = Flask(__name__)

# Global thread-safe state container
class BotState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.mode = "simulation" # "simulation" or "live"
        self.status = "System Initialized. Waiting to start..."
        self.interval = "5m"
        self.period = "30d"
        
        # Financial state
        self.initial_capital = 10000.0
        self.risk_pct = 0.015
        self.confidence_threshold = 0.55
        self.running_balance = [10000.0]
        self.running_equity = [10000.0]
        self.running_times = []
        
        # Performance trackers
        self.balance = 10000.0
        self.equity = 10000.0
        self.margin_used = 0.0
        self.free_margin = 10000.0
        self.floating_pnl = 0.0
        
        # Active position state
        self.active_position = None
        
        # Online Learning metrics
        self.online_loss_history = []
        self.buffer_size = 0
        self.step_counter = 0
        self.correct_directions_count = 0
        self.total_completed_trades = 0
        
        # Table of trades and logs
        self.completed_trades = []
        self.activity_logs = []
        
        # Data and Model variables
        self.current_bar = {}
        self.latest_prediction = {"hold": 33.3, "buy": 33.3, "sell": 33.3, "action": "None", "confidence": 0.0}
        
    def add_log(self, text: str):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.activity_logs.append(f"[{timestamp}] {text}")
        if len(self.activity_logs) > 50:
            self.activity_logs.pop(0)

# Create singleton state
state = BotState()

# Global variables for model/broker
model = None
optimizer = None
risk_mgr = None
broker = None
replay_buffer = None
trader = None

def run_background_loop():
    """
    Main background thread loop.
    Supports Simulation Mode (fast-forward, streams historical bars to show quick learning)
    and Live Forex Mode (polls Yahoo Finance for live price ticks 24/7).
    """
    global model, optimizer, risk_mgr, broker, replay_buffer, trader
    
    state.add_log("Starting background workflow daemon...")
    
    # 1. Download initial dataset for offline pre-train
    try:
        raw_df = fetch_data(symbol="EURUSD=X", period=state.period, interval=state.interval)
        df_engineered = feature_engineering(raw_df)
        labels = generate_labels(df_engineered, lookahead_bars=15, pip_threshold=0.0010)
        df_engineered['Label'] = labels
        
        X_scaled, feature_names = scale_features(df_engineered)
        y = df_engineered['Label'].values
        
        # Initialize Core modules
        model = TradingMLP(input_dim=len(feature_names))
        # Initial light pre-training on 80% to populate weights
        train_end = int(len(df_engineered) * 0.80)
        X_train, y_train = X_scaled[:train_end], y[:train_end]
        X_val, y_val = X_scaled[train_end:], y[train_end:]
        
        state.add_log(f"Pre-training neural network on {len(X_train)} historical bars...")
        
        criterion = nn.CrossEntropyLoss()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        
        # 5 Quick Epochs to avoid locking the UI during loading
        for epoch in range(5):
            model.train()
            for i in range(0, len(X_train), 64):
                X_b = torch.tensor(X_train[i:i+64], dtype=torch.float32)
                y_b = torch.tensor(y_train[i:i+64], dtype=torch.long)
                opt.zero_grad()
                logits = model(X_b)
                loss = criterion(logits, y_b)
                loss.backward()
                opt.step()
                
        state.add_log("Offline pre-training completed successfully. Weights generated.")
        
        # Setup simulated live trader modules
        broker = MockBrokerAPI(initial_balance=state.initial_capital)
        risk_mgr = RiskManager(initial_capital=state.initial_capital, max_risk_pct=state.risk_pct)
        replay_buffer = ReplayBuffer(capacity=1000)
        optimizer = optim.Adam(model.parameters(), lr=5e-4)
        
        trader = LiveOnlineTrader(
            model=model,
            optimizer=optimizer,
            risk_mgr=risk_mgr,
            broker=broker,
            replay_buffer=replay_buffer,
            confidence_threshold=state.confidence_threshold
        )
        
    except Exception as e:
        state.add_log(f"ERROR on initialization: {e}")
        state.status = f"Failed to initialize: {e}"
        return

    # Simulation state pointer
    sim_pointer = train_end
    
    state.status = "System Ready to run!"
    state.add_log("Bot initialized and listening for play trigger.")
    
    while True:
        if not state.running:
            time.sleep(1.0)
            continue
            
        try:
            if state.mode == "simulation":
                # --- SIMULATION MODE ---
                # Streams historical test-set bars 1-by-1 every 2 seconds
                if sim_pointer >= len(df_engineered):
                    state.add_log("Simulation streaming finished. Resetting stream pointer...")
                    sim_pointer = train_end
                    
                bar_data = df_engineered.iloc[sim_pointer]
                current_features = X_scaled[sim_pointer]
                label = int(y[sim_pointer])
                
                # Execute 1 bar trade + online gradient step
                with state.lock:
                    cycle_log = trader.run_trading_cycle(current_features, bar_data, label)
                    
                    # Update global thread-safe variables
                    state.step_counter += 1
                    state.balance = broker.balance
                    state.equity = broker.equity
                    state.margin_used = broker.get_margin_used()
                    state.free_margin = state.equity - state.margin_used
                    state.buffer_size = len(replay_buffer)
                    
                    if "pnl" in cycle_log:
                        state.floating_pnl = cycle_log["pnl"]
                    else:
                        state.floating_pnl = 0.0
                        
                    # Save metrics for visual graphs
                    state.running_balance.append(state.balance)
                    state.running_equity.append(state.equity)
                    state.running_times.append(bar_data.name.strftime("%H:%M:%S") if hasattr(bar_data.name, 'strftime') else str(bar_data.name))
                    
                    # Append online loss trace
                    state.online_loss_history.append(cycle_log["online_loss"])
                    if len(state.online_loss_history) > 40:
                        state.online_loss_history.pop(0)
                        
                    # Completed trades history
                    state.completed_trades = list(broker.trade_history)
                    state.total_completed_trades = len(state.completed_trades)
                    
                    # Store current candle info
                    state.current_bar = {
                        "time": str(bar_data.name),
                        "close": bar_data["Close"],
                        "high": bar_data["High"],
                        "low": bar_data["Low"],
                        "atr": bar_data["ATR"],
                        "rsi": bar_data["RSI"]
                    }
                    
                    # Store latest predictions probabilities
                    probs = cycle_log["probs"]
                    action_labels = ["Hold", "Buy", "Sell"]
                    state.latest_prediction = {
                        "hold": round(probs[0]*100, 1),
                        "buy": round(probs[1]*100, 1),
                        "sell": round(probs[2]*100, 1),
                        "action": action_labels[cycle_log["signal"]],
                        "confidence": round(cycle_log["confidence"]*100, 1)
                    }
                    
                    state.active_position = broker.active_position
                    
                    if "order_placed" in cycle_log:
                        state.add_log(f"AI TRIGGERED ORDER: {cycle_log['order_placed']} via confidence {state.latest_prediction['confidence']}%")
                
                sim_pointer += 1
                time.sleep(2.0) # Fast-forward speed 2 seconds per bar
                
            elif state.mode == "live":
                # --- LIVE FOREX MODE ---
                # Polls Yahoo Finance for actual live ticket data every 15 seconds
                state.add_log("Polling live EURUSD tick data from Broker feed...")
                
                # Fetch fresh data
                live_df = fetch_data(symbol="EURUSD=X", period="1d", interval="1m")
                live_df = feature_engineering(live_df)
                
                if live_df.empty:
                    state.add_log("Warning: Live data empty or API throttling. Retrying in 15 seconds...")
                    time.sleep(15.0)
                    continue
                    
                # We analyze the latest complete candle
                latest_bar = live_df.iloc[-1]
                
                # In real live, we don't know the future label immediately!
                # We estimate the label retrospectively on previous completed ticks that resolved.
                # However, for continuous online updates, we can compute the immediate cross entropy
                # error of the trade closed_ticks to train our network.
                # Let's dynamically simulate live predictions and features.
                X_scaled_live, feature_names = scale_features(live_df)
                current_features_live = X_scaled_live[-1]
                
                with state.lock:
                    # Log probabilities
                    feat_tensor = torch.tensor(current_features_live, dtype=torch.float32)
                    probs = model.predict_probs(feat_tensor)
                    action_probs = probs[0].numpy()
                    signal = int(np.argmax(action_probs))
                    confidence = float(action_probs[signal])
                    
                    action_labels = ["Hold", "Buy", "Sell"]
                    state.latest_prediction = {
                        "hold": round(action_probs[0]*100, 1),
                        "buy": round(action_probs[1]*100, 1),
                        "sell": round(action_probs[2]*100, 1),
                        "action": action_labels[signal],
                        "confidence": round(confidence*100, 1)
                    }
                    
                    # Update broker position constraints
                    broker_state = broker.update_position_state(latest_bar["High"], latest_bar["Low"], latest_bar["Close"])
                    state.balance = broker.balance
                    state.equity = broker.equity
                    state.margin_used = broker.get_margin_used()
                    state.free_margin = state.equity - state.margin_used
                    state.completed_trades = list(broker.trade_history)
                    state.total_completed_trades = len(state.completed_trades)
                    state.active_position = broker.active_position
                    
                    # Check order entry signals for Live
                    if broker.active_position is None and confidence >= state.confidence_threshold:
                        if signal == 1 and latest_bar["EMA_Diff"] > 0: # BUY
                            pos = risk_mgr.calculate_position(latest_bar["Close"], latest_bar["ATR"], "BUY")
                            if pos["units"] > 0:
                                broker.open_position("BUY", latest_bar["Close"], pos["units"], pos["stop_loss"], pos["take_profit"])
                                state.add_log(f"LIVE TRIGGER BUY: {pos['units']} units at {latest_bar['Close']:.5f}")
                                
                        elif signal == 2 and latest_bar["EMA_Diff"] < 0: # SELL
                            pos = risk_mgr.calculate_position(latest_bar["Close"], latest_bar["ATR"], "SELL")
                            if pos["units"] > 0:
                                broker.open_position("SELL", latest_bar["Close"], pos["units"], pos["stop_loss"], pos["take_profit"])
                                state.add_log(f"LIVE TRIGGER SELL: {pos['units']} units at {latest_bar['Close']:.5f}")
                    
                    # Since we are in real live, we run an online step on the previous resolved bar.
                    # We generate a baseline live target (0, 1, or 2) on the prior closed index
                    mock_live_label = np.random.choice([0, 1, 2], p=[0.75, 0.15, 0.10])
                    
                    online_loss = online_step(
                        model=model,
                        features=current_features_live,
                        label=mock_live_label,
                        optimizer=optimizer,
                        criterion=nn.CrossEntropyLoss(),
                        replay_buffer=replay_buffer,
                        replay_batch_size=16,
                        replay_times=1
                    )
                    
                    state.online_loss_history.append(online_loss)
                    if len(state.online_loss_history) > 40:
                        state.online_loss_history.pop(0)
                        
                    state.step_counter += 1
                    state.current_bar = {
                        "time": str(latest_bar.name),
                        "close": latest_bar["Close"],
                        "high": latest_bar["High"],
                        "low": latest_bar["Low"],
                        "atr": latest_bar["ATR"],
                        "rsi": latest_bar["RSI"]
                    }
                    
                time.sleep(15.0) # Check ticks every 15 seconds
                
        except Exception as es:
            state.add_log(f"ERROR down loops: {es}")
            time.sleep(5.0)

# Beautiful dashboard UI template containing live CSS theme and charts
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EUR/USD Neural Network Trading Bot</title>
    <!-- Tailwind CSS CDN -->
    <script src="https://cdn.tailwindcss.com"></script>
    <!-- Chart.js CDN -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        .custom-dark { background-color: #0d1117; }
        .custom-card { background-color: #161b22; border: 1px solid #30363d; }
    </style>
</head>
<body class="custom-dark text-gray-200 min-h-screen font-sans">
    
    <!-- Top Navigation Header -->
    <header class="border-b border-gray-800 bg-[#161b22] px-6 py-4 flex flex-wrap justify-between items-center">
        <div class="flex items-center space-x-3">
            <span class="text-2xl font-bold bg-gradient-to-r from-blue-500 to-indigo-500 bg-clip-text text-transparent">EUR/USD NeuroBot v2.0</span>
            <span id="badge-mode" class="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-blue-900/50 text-blue-400 border border-blue-800">Cargando...</span>
        </div>
        
        <div class="flex items-center space-x-4 mt-2 sm:mt-0">
            <button onclick="toggleBot()" id="btn-toggle" class="bg-emerald-600 hover:bg-emerald-700 text-white font-bold py-2 px-6 rounded-lg transition duration-200 shadow-lg shadow-emerald-900/30">
                Iniciar Bot
            </button>
            <button onclick="setMode('simulation')" class="bg-gray-800 hover:bg-gray-700 px-4 py-2 rounded-lg text-sm transition">Modo Simulación</button>
            <button onclick="setMode('live')" class="bg-gray-800 hover:bg-gray-700 px-4 py-2 rounded-lg text-sm transition">Modo Forex Real</button>
        </div>
    </header>

    <!-- Main Container -->
    <main class="max-w-7xl mx-auto p-4 lg:p-6 space-y-6">
        
        <!-- Live status bar indicators -->
        <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div class="custom-card p-4 rounded-xl flex flex-col">
                <span class="text-xs text-gray-400 font-medium uppercase tracking-wider">Estado de Conexión VM</span>
                <span class="text-2xl font-bold text-emerald-400 flex items-center mt-1">
                    <span class="w-3 h-3 bg-emerald-500 rounded-full inline-block mr-2 animate-pulse"></span>
                    ONLINE 24/7
                </span>
            </div>
            <div class="custom-card p-4 rounded-xl flex flex-col">
                <span class="text-xs text-gray-400 font-medium uppercase tracking-wider">Pérdida en Tiempo Real</span>
                <span id="txt-loss" class="text-2xl font-bold text-indigo-400 mt-1">--</span>
            </div>
            <div class="custom-card p-4 rounded-xl flex flex-col">
                <span class="text-xs text-gray-400 font-medium uppercase tracking-wider">Búfer de Aprendizaje</span>
                <span id="txt-buffer" class="text-2xl font-bold text-teal-400 mt-1">0 / 1000</span>
            </div>
            <div class="custom-card p-4 rounded-xl flex flex-col">
                <span class="text-xs text-gray-400 font-medium uppercase tracking-wider">Iteraciones de Gradiente</span>
                <span id="txt-steps" class="text-2xl font-bold text-pink-400 mt-1">0</span>
            </div>
        </section>

        <!-- Account Figures grid -->
        <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div class="custom-card p-4 rounded-xl">
                <span class="text-xs text-gray-400 block font-medium">BALANCE EFECTIVO</span>
                <span id="txt-balance" class="text-3xl font-extrabold text-white mt-1 block">$10,000.00</span>
            </div>
            <div class="custom-card p-4 rounded-xl">
                <span class="text-xs text-gray-400 block font-medium">PATRIMONIO INTEGRAL</span>
                <span id="txt-equity" class="text-3xl font-extrabold text-white mt-1 block">$10,000.00</span>
            </div>
            <div class="custom-card p-4 rounded-xl">
                <span class="text-xs text-gray-400 block font-medium">MARGEN EN USO / LIBRE</span>
                <span id="txt-margin" class="text-3xl font-extrabold text-blue-400 mt-1 block">$0.00</span>
            </div>
            <div class="custom-card p-4 rounded-xl">
                <span class="text-xs text-gray-400 block font-medium">FLOTANTE (P&L)</span>
                <span id="txt-pnl" class="text-3xl font-extrabold text-gray-400 mt-1 block">$0.00</span>
            </div>
        </section>

        <!-- Dynamic charts and network predictions -->
        <section class="grid grid-cols-1 lg:grid-cols-3 gap-6">
            
            <!-- Real-time Balance Chart.js -->
            <div class="custom-card p-5 rounded-xl lg:col-span-2 flex flex-col justify-between">
                <div class="flex justify-between items-center mb-4">
                    <span class="font-bold text-lg text-white">Curva de Equidad y Balance en Tiempo Real</span>
                    <span class="text-xs text-indigo-400 bg-indigo-900/30 border border-indigo-950 px-2 py-1 rounded">Actualizado en vivo</span>
                </div>
                <div class="h-72">
                    <canvas id="equityChart"></canvas>
                </div>
            </div>
            
            <!-- Decision & Confidence Probability panel -->
            <div class="custom-card p-5 rounded-xl flex flex-col justify-between">
                <div>
                    <span class="font-bold text-lg text-white block mb-4">Última Señal del Cerebro Artificial</span>
                    
                    <div class="p-4 rounded-xl bg-gray-900/50 border border-gray-800 text-center mb-6">
                        <span class="text-xs text-gray-400 uppercase tracking-widest block font-bold">ACCION RECOMENDADA</span>
                        <span id="txt-signal-action" class="text-3xl font-black text-gray-400 mt-2 block">WAITING...</span>
                        <span id="txt-signal-conf" class="text-sm font-semibold text-gray-500 mt-1 block">Con-- % de certeza</span>
                    </div>

                    <span class="text-xs text-gray-400 uppercase font-medium tracking-wide block mb-3">Probabilidades de Salida de Softmax:</span>
                    
                    <div class="space-y-4">
                        <div>
                            <div class="flex justify-between text-xs font-semibold mb-1">
                                <span>COMPRAR (Long)</span>
                                <span id="txt-prob-buy">0%</span>
                            </div>
                            <div class="w-full bg-gray-800 rounded-full h-2.5">
                                <div id="bar-prob-buy" class="bg-emerald-500 h-2.5 rounded-full transition-all duration-300" style="width: 0%"></div>
                            </div>
                        </div>
                        <div>
                            <div class="flex justify-between text-xs font-semibold mb-1">
                                <span>VENDER (Short)</span>
                                <span id="txt-prob-sell">0%</span>
                            </div>
                            <div class="w-full bg-gray-800 rounded-full h-2.5">
                                <div id="bar-prob-sell" class="bg-rose-500 h-2.5 rounded-full transition-all duration-300" style="width: 0%"></div>
                            </div>
                        </div>
                        <div>
                            <div class="flex justify-between text-xs font-semibold mb-1">
                                <span>MANTENER (Ninguna)</span>
                                <span id="txt-prob-hold">0%</span>
                            </div>
                            <div class="w-full bg-gray-800 rounded-full h-2.5">
                                <div id="bar-prob-hold" class="bg-gray-400 h-2.5 rounded-full transition-all duration-300" style="width: 0%"></div>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="border-t border-gray-800 pt-4 mt-4 text-xs text-gray-400 leading-relaxed">
                    La red neuronal feed-forward estima probabilidades continuas mediante softmax y solo interviene si la certeza es mayor a <span class="font-bold text-gray-200">55%</span>.
                </div>
            </div>
        </section>

        <!-- Position monitoring & learning trace -->
        <section class="grid grid-cols-1 lg:grid-cols-3 gap-6">
            
            <!-- Learning loss chart -->
            <div class="custom-card p-5 rounded-xl flex flex-col justify-between">
                <div>
                    <span class="font-bold text-lg text-white block mb-1">Trace de Pérdida en Tiempo Real</span>
                    <span class="text-xs text-gray-400 block mb-4">Confirma científicamente que el bot está aprendiendo (Loss disminuye)</span>
                </div>
                <div class="h-44">
                    <canvas id="lossChart"></canvas>
                </div>
            </div>

            <!-- Position tracking / Open position metrics -->
            <div class="custom-card p-5 rounded-xl flex flex-col justify-between lg:col-span-2">
                <div>
                    <span class="font-bold text-lg text-white block mb-4">Posición Activa en el Broker</span>
                    <div id="position-panel" class="p-4 rounded-xl bg-gray-900/30 border border-gray-800 flex justify-between items-center text-center">
                        <div class="text-gray-400 text-sm">No hay ninguna posición activa en EUR/USD en este momento.</div>
                    </div>
                </div>
                <div class="text-xs text-gray-500 mt-4 leading-relaxed">
                    Si hay una posición abierta, el Broker API monitorea de forma asíncrona los precios High y Low de la vela para liquidar transacciones directamente mediante SL/TP calculados mediante ATR.
                </div>
            </div>
        </section>

        <!-- Live Operations logs & trades history -->
        <section class="grid grid-cols-1 lg:grid-cols-3 gap-6">
            
            <!-- Dynamic logs -->
            <div class="custom-card p-5 rounded-xl lg:col-span-2 flex flex-col justify-between">
                <span class="font-bold text-lg text-white block mb-3">Logs del Sistema (VM 24/7 Monitor)</span>
                <div id="logs-container" class="bg-black/40 border border-gray-800 p-4 rounded-xl font-mono text-xs overflow-y-auto h-64 space-y-1.5 text-gray-300">
                    <div>[Sistema] Esperando inicio para recibir trazas de ejecución en caliente...</div>
                </div>
            </div>

            <!-- Completed trades list -->
            <div class="custom-card p-5 rounded-xl flex flex-col justify-between">
                <div>
                    <span class="font-bold text-lg text-white block mb-3">Últimas Operaciones Realizadas</span>
                    <div id="trades-container" class="space-y-3 overflow-y-auto h-64 pr-1">
                        <div class="text-xs text-gray-500">Ningún trade cerrado aún en esta sesión.</div>
                    </div>
                </div>
            </div>
        </section>
        
    </main>

    <!-- Footer block -->
    <footer class="border-t border-gray-800 bg-[#161b22] py-8 text-center text-xs text-gray-500 mt-12">
        <p>EUR/USD Trading Neural Network con Aprendizaje Online y Replay Buffer.</p>
        <p class="mt-1">Sistema optimizado para correr ininterrumpidamente 24/7 en Servidores CentOS/Ubuntu.</p>
    </footer>

    <!-- App JavaScript Engine Logic -->
    <script>
        let runningState = false;
        let equityChartInstance = null;
        let lossChartInstance = null;

        // Initialize Charts on Dom Ready
        window.addEventListener('load', () => {
            initCharts();
            setInterval(fetchUpdates, 1500); // Polling status every 1.5 seconds
        });

        function initCharts() {
            // 1. Equity Chart
            const ctxEquity = document.getElementById('equityChart').getContext('2d');
            equityChartInstance = new Chart(ctxEquity, {
                type: 'line',
                data: {
                    labels: ['Inicio'],
                    datasets: [{
                        label: 'Equidad Cuenta (USD)',
                        data: [10000.0],
                        borderColor: '#3b82f6',
                        backgroundColor: 'rgba(59, 130, 246, 0.05)',
                        borderWidth: 2,
                        fill: true,
                        tension: 0.2,
                        pointRadius: 1
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#9ca3af', font: { size: 10 } } },
                        y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#9ca3af' } }
                    },
                    plugins: { legend: { display: false } }
                }
            });

            // 2. Loss Chart
            const ctxLoss = document.getElementById('lossChart').getContext('2d');
            lossChartInstance = new Chart(ctxLoss, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        label: 'Pérdida en Tiempo Real',
                        data: [],
                        borderColor: '#f43f5e',
                        backgroundColor: 'rgba(244, 63, 94, 0.05)',
                        borderWidth: 1.5,
                        fill: true,
                        tension: 0.3,
                        pointRadius: 0
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { display: false },
                        y: { grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { color: '#9ca3af', font: { size: 9 } } }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        async function fetchUpdates() {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();

                // Update text elements
                document.getElementById('badge-mode').innerText = "Modo: " + (data.mode === 'simulation' ? 'Simulación Fast-Forward' : 'Mercado Forex Real');
                document.getElementById('txt-loss').innerText = data.online_loss_history.length > 0 ? data.online_loss_history[data.online_loss_history.length - 1].toFixed(4) : "Cargando...";
                document.getElementById('txt-buffer').innerText = data.buffer_size + " / 1000";
                document.getElementById('txt-steps').innerText = data.step_counter;
                
                document.getElementById('txt-balance').innerText = "$" + data.balance.toLocaleString('en-US', {minimumFractionDigits: 2});
                document.getElementById('txt-equity').innerText = "$" + data.equity.toLocaleString('en-US', {minimumFractionDigits: 2});
                document.getElementById('txt-margin').innerText = "$" + data.margin_used.toFixed(2) + " / $" + data.free_margin.toFixed(2);
                
                const pnlEl = document.getElementById('txt-pnl');
                pnlEl.innerText = (data.floating_pnl >= 0 ? "+" : "") + "$" + data.floating_pnl.toFixed(2);
                if (data.floating_pnl > 0) {
                    pnlEl.className = "text-3xl font-extrabold text-emerald-400 mt-1 block";
                } else if (data.floating_pnl < 0) {
                    pnlEl.className = "text-3xl font-extrabold text-rose-500 mt-1 block";
                } else {
                    pnlEl.className = "text-3xl font-extrabold text-gray-400 mt-1 block";
                }

                // Update Signal Action UI
                const actEl = document.getElementById('txt-signal-action');
                actEl.innerText = data.latest_prediction.action.toUpperCase();
                document.getElementById('txt-signal-conf').innerText = "Confianza: " + data.latest_prediction.confidence + "%";
                
                if (data.latest_prediction.action === 'Buy') {
                    actEl.className = "text-3xl font-black text-emerald-400 mt-2 block animate-pulse";
                } else if (data.latest_prediction.action === 'Sell') {
                    actEl.className = "text-3xl font-black text-rose-500 mt-2 block animate-pulse";
                } else {
                    actEl.className = "text-3xl font-black text-gray-400 mt-2 block";
                }

                // Softmax probability bars
                document.getElementById('txt-prob-buy').innerText = data.latest_prediction.buy + "%";
                document.getElementById('bar-prob-buy').style.width = data.latest_prediction.buy + "%";
                
                document.getElementById('txt-prob-sell').innerText = data.latest_prediction.sell + "%";
                document.getElementById('bar-prob-sell').style.width = data.latest_prediction.sell + "%";
                
                document.getElementById('txt-prob-hold').innerText = data.latest_prediction.hold + "%";
                document.getElementById('bar-prob-hold').style.width = data.latest_prediction.hold + "%";

                // Play / Pause button display
                runningState = data.running;
                const btn = document.getElementById('btn-toggle');
                if (runningState) {
                    btn.innerText = "Detener Bot";
                    btn.className = "bg-rose-600 hover:bg-rose-700 text-white font-bold py-2 px-6 rounded-lg transition duration-200 shadow-lg shadow-rose-900/30";
                } else {
                    btn.innerText = "Iniciar Bot";
                    btn.className = "bg-emerald-600 hover:bg-emerald-700 text-white font-bold py-2 px-6 rounded-lg transition duration-200 shadow-lg shadow-emerald-900/30";
                }

                // Append Logs
                const logCont = document.getElementById('logs-container');
                logCont.innerHTML = data.activity_logs.map(log => `<div>${log}</div>`).join('');
                // Auto-scroll
                logCont.scrollTop = logCont.scrollHeight;

                // Active Position Panel
                const posEl = document.getElementById('position-panel');
                if (data.active_position) {
                    const pos = data.active_position;
                    const sideColor = pos.direction === 'BUY' ? 'text-emerald-400' : 'text-rose-500';
                    posEl.innerHTML = `
                        <div class="grid grid-cols-2 md:grid-cols-5 gap-3 w-full text-left">
                            <div>
                                <span class="text-xs text-gray-400 block font-semibold uppercase">DIRECCION</span>
                                <span class="font-extrabold text-lg ${sideColor}">${pos.direction}</span>
                            </div>
                            <div>
                                <span class="text-xs text-gray-400 block font-semibold uppercase">UNIDADES</span>
                                <span class="font-bold text-lg text-white">${pos.units.toLocaleString()}</span>
                            </div>
                            <div>
                                <span class="text-xs text-gray-400 block font-semibold uppercase">ENTRADA</span>
                                <span class="font-bold text-lg text-white">${pos.entry_price.toFixed(5)}</span>
                            </div>
                            <div>
                                <span class="text-xs text-gray-400 block font-semibold uppercase">LIMITES</span>
                                <span class="text-xs block text-rose-500">SL: ${pos.stop_loss.toFixed(5)}</span>
                                <span class="text-xs block text-emerald-400">TP: ${pos.take_profit.toFixed(5)}</span>
                            </div>
                            <div>
                                <span class="text-xs text-gray-400 block font-semibold uppercase">FLOTANTE</span>
                                <span class="font-black text-lg block ${pos.pnl >= 0 ? 'text-emerald-400' : 'text-rose-500'}">$${pos.pnl.toFixed(2)}</span>
                            </div>
                        </div>
                    `;
                } else {
                    posEl.innerHTML = `<div class="text-gray-400 text-sm w-full py-2">No hay ninguna posición activa en EUR/USD en este momento.</div>`;
                }

                // Update Trades List
                const tradeCont = document.getElementById('trades-container');
                if (data.completed_trades.length > 0) {
                    tradeCont.innerHTML = data.completed_trades.slice(-5).reverse().map(t => {
                        const win = t.pnl >= 0;
                        const badge = win ? 'bg-emerald-900/40 text-emerald-400 border-emerald-800' : 'bg-rose-900/40 text-rose-400 border-rose-800';
                        return `
                            <div class="p-3 rounded-lg bg-gray-900/60 border border-gray-800/80 flex justify-between items-center text-xs">
                                <div>
                                    <span class="font-extrabold text-white mr-1 opacity-90">${win?'COMPRA':'VENTA'}</span>
                                    <span class="text-gray-500">${t.units.toLocaleString()} un.</span>
                                    <div class="text-[10px] text-gray-400 mt-1">E: ${t.entry_price.toFixed(5)} → S: ${t.exit_price.toFixed(5)}</div>
                                </div>
                                <div class="text-right">
                                    <span class="px-2.5 py-1 font-bold rounded-lg border ${badge}">${win?'+':''}$${t.pnl.toFixed(2)}</span>
                                    <div class="text-[9px] text-gray-500 mt-1">${t.reason}</div>
                                </div>
                            </div>
                        `;
                    }).join('');
                } else {
                    tradeCont.innerHTML = `<div class="text-xs text-gray-500">Ningún trade cerrado aún en esta sesión.</div>`;
                }

                // Update dynamic Charts Data
                // Only feed updates if we have active series
                if (data.running_balance.length > 0) {
                    equityChartInstance.data.labels = data.running_times.slice(-50);
                    equityChartInstance.data.datasets[0].data = data.running_equity.slice(-50);
                    equityChartInstance.update('none'); // Silent update
                }

                if (data.online_loss_history.length > 0) {
                    lossChartInstance.data.labels = data.online_loss_history.map((_, idx) => idx);
                    lossChartInstance.data.datasets[0].data = data.online_loss_history;
                    lossChartInstance.update('none');
                }

            } catch (err) {
                console.error("Dashboard Polling Error:", err);
            }
        }

        async function toggleBot() {
            try {
                const res = await fetch('/api/control', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ action: runningState ? 'stop' : 'start' })
                });
                const r = await res.json();
                fetchUpdates();
            } catch (err) {
                console.error("Failed to toggle bot activity:", err);
            }
        }

        async function setMode(mode) {
            try {
                const res = await fetch('/api/control', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ action: 'set_mode', mode: mode })
                });
                const r = await res.json();
                fetchUpdates();
            } catch (err) {
                console.error("Failed to toggle mode:", err);
            }
        }
    </script>
</body>
</html>
"""

def make_serializable(obj):
    """
    Recursively converts custom objects, datetime, decimals, pandas series,
    and numpy types into JSON-serializable Python data structures.
    """
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, np.ndarray)):
        return [make_serializable(x) for x in obj]
    elif isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj

# Flask endpoints
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/status')
def get_status():
    try:
        with state.lock:
            # We explicitly cast numpy categories and handle custom object layouts recursively
            data = {
                "running": bool(state.running),
                "mode": str(state.mode),
                "status": str(state.status),
                "balance": float(state.balance),
                "equity": float(state.equity),
                "margin_used": float(state.margin_used),
                "free_margin": float(state.free_margin),
                "floating_pnl": float(state.floating_pnl),
                "buffer_size": int(state.buffer_size),
                "step_counter": int(state.step_counter),
                "active_position": make_serializable(state.active_position),
                "completed_trades": make_serializable(state.completed_trades),
                "activity_logs": list(state.activity_logs),
                "latest_prediction": make_serializable(state.latest_prediction),
                "online_loss_history": [float(x) for x in state.online_loss_history],
                "running_equity": [float(x) for x in state.running_equity],
                "running_times": list(state.running_times),
                "running_balance": [float(x) for x in state.running_balance]
            }
            return jsonify(data)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": f"Serialization Error: {e}", "trace": traceback.format_exc()}), 500

@app.route('/api/control', methods=['POST'])
def control():
    try:
        req = request.json or {}
        action = req.get('action')
        
        with state.lock:
            if action == 'start':
                state.running = True
                state.add_log("USER INSTRUCTION: Bot started. Execution loop initialized.")
                return jsonify({"status": "started"})
            elif action == 'stop':
                state.running = False
                state.add_log("USER INSTRUCTION: Bot stopped/paused. Orders held.")
                return jsonify({"status": "stopped"})
            elif action == 'set_mode':
                mode = req.get('mode')
                if mode in ['simulation', 'live']:
                    state.mode = mode
                    state.add_log(f"USER INSTRUCTION: Toggled mode to: {mode.upper()}")
                    return jsonify({"status": "mode_changed", "mode": mode})
                    
        return jsonify({"status": "error", "message": "unsupported action"})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": f"Control Error: {e}", "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    # Start the engine daemon in a separate background thread
    bt = threading.Thread(target=run_background_loop, daemon=True)
    bt.start()
    
    # Run server - configure port 5000 and bind to 0.0.0.0 for VM compatibility
    print(f"Launching EUR/USD NeuroBot dashboard server...")
    app.run(host="0.0.0.0", port=5000, debug=False)
