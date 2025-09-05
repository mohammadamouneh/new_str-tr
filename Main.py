#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced PyQt5 crypto trading application with:
- BacktestTab: Existing backtesting functionality (unchanged)
- LiveTradingTab: Live/Paper trading on Binance using the same SMC strategy
- Both tabs use identical Order Block (OB) rebound entry strategy
- Risk-based position sizing and volatility-adjusted stop-loss
"""

import os
import sys
import time
import traceback
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict
from enum import Enum
from datetime import datetime, timedelta
import json

import pandas as pd
import numpy as np
#from dotenv import load_dotenv

# Third-party libs
try:
    from smartmoneyconcepts import smc
    import pandas_ta as ta
    import ccxt
except Exception as e:
    print(f"Missing libraries: {e}")
    print("Run: pip install pandas numpy smartmoneyconcepts python-dotenv PyQt5 pandas_ta ccxt")
    raise

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QTextEdit, QSplitter, QProgressBar,
    QTabWidget, QCheckBox, QComboBox, QScrollArea, QFrame, QLineEdit, QGridLayout
)

# -------------------------
# Config For Simple OB Strategy
# -------------------------
# Build a reliable path to the data folder (must be in the same dir as the script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CRYPTO_DATA_FOLDER = os.path.join(SCRIPT_DIR, "crypto_data")
TRADE_TIMEFRAME = "1h"
BINANCE_FEE = 0.001
RISK_PER_TRADE = 0.02         # Risk 2% of equity per trade
ATR_LENGTH = 14
ATR_MULTIPLIER = 1.0          # Multiplier for a tight SL (1x ATR below the zone)
OB_LOOKBACK = 20              # How many bars back to look for a recent OB

# Concurrency: reduce to avoid many simultaneous CCXT clients
MAX_CONCURRENT_WORKERS = 4

# Logging to file for easier debugging
LOG_FILE = "debug_backtest.log"
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(LOG_FILE, encoding='utf-8')])
logger = logging.getLogger("crypto_trader")

# -------------------------
# Enums and Data Classes
# -------------------------
class TradingMode(Enum):
    PAPER = "Paper Trading"
    LIVE = "Live Trading"

@dataclass
class PairConfig:
    symbol: str
    enabled: bool = True
    amount: float = 300.0

@dataclass
class Position:
    symbol: str
    size: float
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    # New fields for equity usage tracking
    entry_time: pd.Timestamp = pd.Timestamp(0)
    equity_used: float = 0.0

@dataclass
class TradeLog:
    pnl: float
    entry_time: pd.Timestamp
    equity_used: float

# -------------------------
# Helpers
# -------------------------
def load_pairs(file_path: str) -> List[str]:
    if not os.path.exists(file_path):
        return []
    with open(file_path, 'r') as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]

def rsi_series(close: pd.Series, length: int = 14) -> pd.Series:
    # Wilder's RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/length, min_periods=length, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    try:
        swing_highs_lows = smc.swing_highs_lows(df)
    except Exception:
        swing_highs_lows = None

    # CHOCH/BOS
    try:
        choch = smc.bos_choch(df, swing_highs_lows=swing_highs_lows)
        df['CHOCH'] = choch['CHOCH'] if 'CHOCH' in choch.columns else 0
    except Exception:
        df['CHOCH'] = 0

    # OB
    try:
        order_blocks = smc.ob(df, swing_highs_lows=swing_highs_lows)
        df['OB'] = order_blocks['OB'] if 'OB' in order_blocks.columns else 0
        df['OB_bottom'] = order_blocks['Bottom'] if 'Bottom' in order_blocks.columns else pd.NA
        df['OB_top'] = order_blocks['Top'] if 'Top' in order_blocks.columns else pd.NA
    except Exception:
        df['OB'] = 0
        df['OB_bottom'] = pd.NA
        df['OB_top'] = pd.NA

    # FVG
    try:
        fvgs = smc.fvg(df)
        df['FVG'] = fvgs['FVG'] if 'FVG' in fvgs.columns else 0
        df['FVG_bottom'] = fvgs['Bottom'] if 'Bottom' in fvgs.columns else pd.NA
        df['FVG_top'] = fvgs['Top'] if 'Top' in fvgs.columns else pd.NA
    except Exception:
        df['FVG'] = 0
        df['FVG_bottom'] = pd.NA
        df['FVG_top'] = pd.NA

    # RSI
    try:
        df['RSI'] = rsi_series(df['close'].astype(float), 14)
    except Exception:
        df['RSI'] = 50.0

    # numeric safety
    for col in ['CHOCH','OB','FVG']:
        if col not in df.columns:
            df[col] = 0
    df[['open','high','low','close']] = df[['open','high','low','close']].astype(float)
    return df

def is_one_flag(val) -> bool:
    try:
        if val is None: return False
        if isinstance(val, (bool, np.bool_)): return bool(val)
        if isinstance(val, (int, np.integer)): return int(val) == 1
        if isinstance(val, (float, np.floating)):
            if np.isnan(val): return False
            return int(val) == 1
        return int(val) == 1
    except Exception:
        return False

def find_last_ob_before(df: pd.DataFrame, idx: int, max_lookback: int) -> Optional[int]:
    start = max(0, idx - max_lookback)
    for j in range(idx-1, start-1, -1):
        try:
            if is_one_flag(df.at[j, 'OB']): return j
        except Exception:
            continue
    return None

def is_bullish_rejection(df: pd.DataFrame, bar_idx: int, zone_top: float, zone_bot: float) -> bool:
    if zone_top is None or zone_bot is None: return False
    if bar_idx <= 0 or bar_idx >= len(df): return False
    o = df['open'].iat[bar_idx]; c = df['close'].iat[bar_idx]; h = df['high'].iat[bar_idx]; l = df['low'].iat[bar_idx]
    prev_c = df['close'].iat[bar_idx-1]
    # Touch zone and close strong
    touches = ((l <= zone_top and h >= zone_bot) or (l <= zone_bot and h >= zone_top) or (zone_bot <= l <= zone_top) or (zone_bot <= h <= zone_top))
    # bullish candle or engulfing
    body_up = (c > o) and (c > prev_c)
    engulf = (c > df['open'].iat[bar_idx-1]) and (o <= df['close'].iat[bar_idx-1])
    hammer_like = (c > o) and ((o - l) > (h - c)) and ((o - l) > (c - o))
    return bool(touches and (body_up or engulf or hammer_like))

def _pivot_highs(series: pd.Series, left: int = 2, right: int = 2) -> pd.Series:
    """Return boolean series where a pivot high is True."""
    highs = series.values
    n = len(highs)
    piv = np.zeros(n, dtype=bool)
    for i in range(left, n - right):
        window_left = highs[i - left:i]
        window_right = highs[i+1:i+1+right]
        if np.all(highs[i] > window_left) and np.all(highs[i] >= window_right):
            piv[i] = True
    return pd.Series(piv, index=series.index)

def find_forward_resistances(df: pd.DataFrame, entry_idx: int, lookforward: int = 200, max_levels: int = 1) -> List[Tuple[int, float]]:
    end = min(len(df)-1, entry_idx + lookforward)
    if entry_idx + 3 > end:
        return []
    ph = _pivot_highs(df['high'], left=2, right=2)
    levels: List[Tuple[int, float]] = []
    for j in range(entry_idx+1, end+1):
        if bool(ph.iat[j]):
            levels.append((j, float(df['high'].iat[j])))
            if len(levels) >= max_levels:
                break
    # Fallbacks if not enough pivots found
    if not levels:
        seg = df['high'].iloc[entry_idx+1:end+1]
        if not seg.empty:
            idx = int(seg.idxmax())
            levels.append((idx, float(seg.max())))
    return levels[:max_levels]

# ==============================================================================
# BacktestWorker class (UNCHANGED)
# ==============================================================================
class BacktestWorker(QThread):
    update_status = pyqtSignal(str)
    finished_pair = pyqtSignal(str, list) # Now returns a list of trades
    update_result = pyqtSignal(str, float, float, int, float, float, float)

    def __init__(self, symbol: str, capital: float, data_folder: str, lookback_days: int):
        super().__init__()
        self.symbol = symbol
        self.initial_capital = capital
        self.data_folder = data_folder
        self.lookback_days = int(lookback_days)
        self._running = True
        self.all_trades_log: List[TradeLog] = []

    def stop(self):
        self._running = False

    def log_emit(self, msg: str):
        try:
            self.update_status.emit(msg)
        except Exception:
            logger.info(msg)

    def run(self):
        try:
            # 1. --- Load Data from CSV and Compute Indicators ---
            self.log_emit(f"[{self.symbol}] Loading data from local CSV...")
            symbol_filename = self.symbol.replace('/', '')
            file_path = os.path.join(self.data_folder, f"{symbol_filename}_{TRADE_TIMEFRAME}.csv")

            if not os.path.exists(file_path):
                self.log_emit(f"[{self.symbol}] Data file not found at: {file_path}. Skipping.")
                return

            try:
                df = pd.read_csv(file_path)
                df.rename(columns={
                    'Open_time': 'timestamp', 'Open': 'open', 'High': 'high',
                    'Low': 'low', 'Close': 'close', 'Volume': 'volume'
                }, inplace=True)
                required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
                if not all(col in df.columns for col in required_cols):
                    self.log_emit(f"[{self.symbol}] CSV file {file_path} is missing required columns. Skipping.")
                    return
                df = df[required_cols]
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            except Exception as e:
                self.log_emit(f"[{self.symbol}] Error reading or processing CSV file {file_path}: {e}")
                return

            if not df.empty and self.lookback_days > 0:
                end_date = df['timestamp'].max()
                start_date = end_date - pd.Timedelta(days=self.lookback_days)
                df = df[df['timestamp'] >= start_date].copy()

            df = compute_indicators(df)
            df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=ATR_LENGTH)
            df.dropna(subset=['open', 'high', 'low', 'close', 'ATR'], inplace=True)
            df.reset_index(drop=True, inplace=True)

            if df.empty:
                self.log_emit(f"[{self.symbol}] Not enough data after indicator processing. Skipping.")
                return

            # 2. --- Backtesting Loop ---
            position: Optional[Position] = None
            capital = self.initial_capital
            total_fees = 0.0

            for i in range(1, len(df)):
                if not self._running: break
                row = df.iloc[i]

                if position:
                    pnl = 0
                    if row['low'] <= position.stop_loss_price:
                        exit_price = position.stop_loss_price
                        loss = position.size * (position.entry_price - exit_price)
                        fee = (position.size * position.entry_price + position.size * exit_price) * BINANCE_FEE
                        pnl = -loss - fee
                        self.log_emit(f"[{self.symbol}] STOP-LOSS @ {exit_price:.4f}. PnL: ${pnl:.2f}")
                    elif row['high'] >= position.take_profit_price:
                        exit_price = position.take_profit_price
                        profit = position.size * (exit_price - position.entry_price)
                        fee = (position.size * position.entry_price + position.size * exit_price) * BINANCE_FEE
                        pnl = profit - fee
                        self.log_emit(f"[{self.symbol}] TAKE-PROFIT @ {exit_price:.4f}. PnL: ${pnl:.2f}")
                    
                    if pnl != 0:
                        capital += pnl
                        total_fees += abs(pnl) - (position.size * abs(exit_price - position.entry_price)) # Simplified fee calc
                        self.all_trades_log.append(TradeLog(pnl=pnl, entry_time=position.entry_time, equity_used=position.equity_used))
                        position = None
                        continue

                if position is None:
                    ob_idx = find_last_ob_before(df, i, max_lookback=OB_LOOKBACK)
                    if ob_idx is not None:
                        zone_top = df['OB_top'].iat[ob_idx]
                        zone_bot = df['OB_bottom'].iat[ob_idx]
                        if pd.notna(zone_top) and pd.notna(zone_bot) and is_bullish_rejection(df, i, zone_top, zone_bot):
                            entry_price = row['close']
                            atr_val = row['ATR']
                            stop_loss_price = float(zone_bot) - (atr_val * ATR_MULTIPLIER)
                            resistances = find_forward_resistances(df, i, lookforward=200, max_levels=1)
                            if not resistances: continue
                            take_profit_price = resistances[0][1]
                            if not (take_profit_price > entry_price > stop_loss_price): continue
                            capital_to_risk = capital * RISK_PER_TRADE
                            risk_per_unit = entry_price - stop_loss_price
                            if risk_per_unit <= 0: continue
                            size = capital_to_risk / risk_per_unit
                            equity_used = size * entry_price
                            
                            position = Position(
                                symbol=self.symbol, size=size, entry_price=entry_price,
                                stop_loss_price=stop_loss_price, take_profit_price=take_profit_price,
                                entry_time=row['timestamp'], equity_used=equity_used
                            )
                            self.log_emit(f"[{self.symbol}] BUY {size:.4f} @ {entry_price:.4f} | SL {stop_loss_price:.4f} TP {take_profit_price:.4f} | Equity Used: ${equity_used:.2f}")

            # --- Final Reporting ---
            total_pnl = capital - self.initial_capital
            num_trades = len(self.all_trades_log)
            win_trades = sum(1 for t in self.all_trades_log if t.pnl > 0)
            win_rate = (win_trades / num_trades * 100) if num_trades > 0 else 0.0
            roi = (total_pnl / self.initial_capital * 100) if self.initial_capital > 0 else 0.0

            self.update_result.emit(self.symbol, total_pnl, roi, num_trades, win_rate, 0, total_fees)
            self.log_emit(f"[{self.symbol}] FINISHED: PnL ${total_pnl:.2f}, Trades {num_trades}, WinRate {win_rate:.2f}%, ROI {roi:.2f}%")

        except Exception as e:
            logger.exception(f"Worker fatal error for {self.symbol}: {e}")
            self.log_emit(f"[BT] Worker Error on {self.symbol}: {e}")
        finally:
            self.finished_pair.emit(self.symbol, self.all_trades_log)

# ==============================================================================
# NEW: LiveTradeWorker class for live/paper trading on Binance
# ==============================================================================
class LiveTradeWorker(QThread):
    update_status = pyqtSignal(str)
    finished = pyqtSignal()
    
    def __init__(self, pair_configs: List[PairConfig], trading_mode: TradingMode):
        super().__init__()
        self.pair_configs = {config.symbol: config for config in pair_configs if config.enabled and config.amount > 0}
        self.trading_mode = trading_mode
        self._running = True
        self.positions: Dict[str, Position] = {}
        self.exchange = None
        self.setup_exchange()

    def setup_exchange(self):
        """Setup Binance exchange connection"""
        try:
            # Load API keys from .env file
            #load_dotenv()
            
            if self.trading_mode == TradingMode.LIVE:
                api_key = os.getenv('BINANCE_API_KEY')
                api_secret = os.getenv('BINANCE_SECRET')
                if not api_key or not api_secret:
                    self.log_emit("ERROR: Binance API credentials not found in .env file for live trading")
                    return
                
                self.exchange = ccxt.binance({
                    'apiKey': api_key,
                    'secret': api_secret,
                    'sandbox': False,
                    'enableRateLimit': True,
                })
            else:  # Paper trading
                self.exchange = ccxt.binance({
                    'sandbox': True,  # Use testnet for paper trading
                    'enableRateLimit': True,
                })
            
            self.log_emit(f"[LIVE] {self.trading_mode.value} exchange setup complete")
            
        except Exception as e:
            self.log_emit(f"[LIVE] Error setting up exchange: {e}")
            self.exchange = None

    def stop(self):
        self._running = False

    def log_emit(self, msg: str):
        try:
            self.update_status.emit(msg)
        except Exception:
            logger.info(msg)

    def get_live_data(self, symbol: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """Fetch live OHLCV data from Binance"""
        try:
            if not self.exchange:
                return None
                
            # Convert ADAUSDT format to ADA/USDT for ccxt
            if symbol.endswith('USDT'):
                ccxt_symbol = symbol[:-4] + '/USDT'
            else:
                ccxt_symbol = symbol
                
            ohlcv = self.exchange.fetch_ohlcv(ccxt_symbol, TRADE_TIMEFRAME, limit=limit)
            
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = compute_indicators(df)
            df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=ATR_LENGTH)
            df.dropna(subset=['open', 'high', 'low', 'close', 'ATR'], inplace=True)
            df.reset_index(drop=True, inplace=True)
            
            return df
            
        except Exception as e:
            self.log_emit(f"[LIVE] Error fetching data for {symbol}: {e}")
            return None

    def check_entry_signal(self, df: pd.DataFrame, symbol: str) -> Optional[Position]:
        """Check for entry signal using the same strategy as backtest"""
        if len(df) < OB_LOOKBACK + 10:
            return None
            
        current_idx = len(df) - 1
        current_row = df.iloc[current_idx]
        
        # Look for recent Order Block
        ob_idx = find_last_ob_before(df, current_idx, max_lookback=OB_LOOKBACK)
        if ob_idx is None:
            return None
            
        zone_top = df['OB_top'].iat[ob_idx]
        zone_bot = df['OB_bottom'].iat[ob_idx]
        
        if pd.isna(zone_top) or pd.isna(zone_bot):
            return None
            
        # Check for bullish rejection
        if not is_bullish_rejection(df, current_idx, zone_top, zone_bot):
            return None
            
        # Calculate entry parameters
        entry_price = current_row['close']
        atr_val = current_row['ATR']
        stop_loss_price = float(zone_bot) - (atr_val * ATR_MULTIPLIER)
        
        # Find resistance levels for TP
        resistances = find_forward_resistances(df, current_idx, lookforward=50, max_levels=1)
        if not resistances:
            # Use a simple 2:1 reward-to-risk ratio if no resistance found
            risk = entry_price - stop_loss_price
            take_profit_price = entry_price + (risk * 2)
        else:
            take_profit_price = resistances[0][1]
            
        if not (take_profit_price > entry_price > stop_loss_price):
            return None
            
        # Calculate position size based on risk management
        config = self.pair_configs[symbol]
        capital_to_risk = config.amount * RISK_PER_TRADE
        risk_per_unit = entry_price - stop_loss_price
        
        if risk_per_unit <= 0:
            return None
            
        size = capital_to_risk / risk_per_unit
        equity_used = size * entry_price
        
        # Create position
        position = Position(
            symbol=symbol,
            size=size,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            entry_time=current_row['timestamp'],
            equity_used=equity_used
        )
        
        return position

    def execute_trade(self, position: Position, action: str) -> bool:
        """Execute trade on Binance (or simulate for paper trading)"""
        try:
            if self.trading_mode == TradingMode.PAPER:
                # Paper trading - just log the trade
                self.log_emit(f"[PAPER] {action} {position.symbol}: {position.size:.4f} @ {position.entry_price:.4f}")
                return True
            else:
                # Live trading - execute actual trade
                if not self.exchange:
                    return False
                    
                # Convert symbol format
                if position.symbol.endswith('USDT'):
                    ccxt_symbol = position.symbol[:-4] + '/USDT'
                else:
                    ccxt_symbol = position.symbol
                    
                if action == "BUY":
                    order = self.exchange.create_market_buy_order(ccxt_symbol, position.size)
                    self.log_emit(f"[LIVE] BUY executed for {position.symbol}: {order}")
                elif action == "SELL":
                    order = self.exchange.create_market_sell_order(ccxt_symbol, position.size)
                    self.log_emit(f"[LIVE] SELL executed for {position.symbol}: {order}")
                    
                return True
                
        except Exception as e:
            self.log_emit(f"[LIVE] Error executing {action} for {position.symbol}: {e}")
            return False

    def check_exit_conditions(self, position: Position, current_price: float, current_low: float, current_high: float) -> Optional[str]:
        """Check if position should be closed"""
        if current_low <= position.stop_loss_price:
            return "STOP_LOSS"
        elif current_high >= position.take_profit_price:
            return "TAKE_PROFIT"
        return None

    def run(self):
        """Main trading loop"""
        try:
            if not self.exchange:
                self.log_emit("[LIVE] Exchange not initialized. Stopping.")
                return
                
            self.log_emit(f"[LIVE] Starting {self.trading_mode.value} for {len(self.pair_configs)} pairs")
            
            while self._running:
                for symbol, config in self.pair_configs.items():
                    if not self._running:
                        break
                        
                    try:
                        # Get live data
                        df = self.get_live_data(symbol)
                        if df is None or len(df) < 20:
                            continue
                            
                        current_price = df['close'].iloc[-1]
                        current_low = df['low'].iloc[-1]
                        current_high = df['high'].iloc[-1]
                        
                        # Check existing position
                        if symbol in self.positions:
                            position = self.positions[symbol]
                            exit_reason = self.check_exit_conditions(position, current_price, current_low, current_high)
                            
                            if exit_reason:
                                if exit_reason == "STOP_LOSS":
                                    exit_price = position.stop_loss_price
                                    pnl = position.size * (position.entry_price - exit_price) - (position.size * position.entry_price * BINANCE_FEE * 2)
                                    self.log_emit(f"[LIVE] {symbol} STOP-LOSS @ {exit_price:.4f}. PnL: ${pnl:.2f}")
                                else:  # TAKE_PROFIT
                                    exit_price = position.take_profit_price
                                    pnl = position.size * (exit_price - position.entry_price) - (position.size * position.entry_price * BINANCE_FEE * 2)
                                    self.log_emit(f"[LIVE] {symbol} TAKE-PROFIT @ {exit_price:.4f}. PnL: ${pnl:.2f}")
                                
                                # Execute exit trade
                                if self.execute_trade(position, "SELL"):
                                    del self.positions[symbol]
                        
                        else:
                            # Check for entry signal
                            potential_position = self.check_entry_signal(df, symbol)
                            if potential_position:
                                # Execute entry trade
                                if self.execute_trade(potential_position, "BUY"):
                                    self.positions[symbol] = potential_position
                                    self.log_emit(f"[LIVE] {symbol} BUY {potential_position.size:.4f} @ {potential_position.entry_price:.4f} | SL {potential_position.stop_loss_price:.4f} TP {potential_position.take_profit_price:.4f}")
                        
                    except Exception as e:
                        self.log_emit(f"[LIVE] Error processing {symbol}: {e}")
                        continue
                
                # Wait before next iteration (1 minute for 1h timeframe)
                if self._running:
                    time.sleep(60)  # Check every minute
                    
        except Exception as e:
            self.log_emit(f"[LIVE] Fatal error in trading loop: {e}")
            logger.exception("LiveTradeWorker fatal error")
        finally:
            self.log_emit("[LIVE] Trading stopped")
            self.finished.emit()

# -------------------------
# UI Components
# -------------------------
class BacktestTab(QWidget):
    log_signal = pyqtSignal(str)

    def __init__(self, pairs: List[str]):
        super().__init__()
        self.pairs = list(pairs)
        self.pending = list(self.pairs)   # queue
        self.workers: List[BacktestWorker] = []
        self.active_workers = {}
        self.completed_workers = 0
        self.all_trades_master_log: List[TradeLog] = [] # Master log for all pairs
        self._reset_cumulative_stats()

        # UI
        layout = QVBoxLayout(self)
        top_hbox = QHBoxLayout()

        settings_group = QHBoxLayout()
        settings_group.addWidget(QLabel("Backtesting Duration (Days):"))
        self.days = QSpinBox(); self.days.setRange(30, 5000); self.days.setValue(365)
        settings_group.addWidget(self.days)

        settings_group.addWidget(QLabel("Initial Capital per Coin (USDT):"))
        self.capital_input = QDoubleSpinBox(); self.capital_input.setDecimals(2); self.capital_input.setRange(10.0, 1_000_000.0); self.capital_input.setValue(10000.0)
        settings_group.addWidget(self.capital_input)

        top_hbox.addLayout(settings_group); top_hbox.addStretch(1)

        self.start_all_btn = QPushButton("Start Full Backtest")
        self.stop_all_btn = QPushButton("Stop All")
        self.clear_btn = QPushButton("Clear Results")
        top_hbox.addWidget(self.start_all_btn); top_hbox.addWidget(self.stop_all_btn); top_hbox.addWidget(self.clear_btn)
        layout.addLayout(top_hbox)

        progress_hbox = QHBoxLayout()
        self.progress_bar = QProgressBar(self)
        progress_hbox.addWidget(self.progress_bar)
        self.cumulative_pnl_lbl = QLabel("Cumulative Session PnL: $0.00")
        progress_hbox.addWidget(self.cumulative_pnl_lbl)
        layout.addLayout(progress_hbox)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Symbol", "PnL ($)", "ROI (%)", "Trades", "Wins", "Win Rate (%)", "Fees ($)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        layout.addWidget(QLabel(f"Backtest will run for all {len(self.pairs)} pairs found in pairs - Copy.txt:"))
        layout.addWidget(self.table)

        self.start_all_btn.clicked.connect(self.start_full_backtest)
        self.stop_all_btn.clicked.connect(self.stop_all_backtests)
        self.clear_btn.clicked.connect(self.clear_results)

    def _log(self, msg: str):
        self.log_signal.emit(msg); logger.info(msg)

    def _reset_cumulative_stats(self):
        self.cumulative_pnl = 0.0
        self.cumulative_trades = 0
        self.cumulative_wins = 0
        self.cumulative_equity_used = 0.0
        self.cumulative_fees = 0.0
        self.completed_workers = 0
        self.all_trades_master_log = [] # Clear the master log

    def start_full_backtest(self):
        if self.active_workers:
            QMessageBox.warning(self, "In Progress", "A backtest is already running.")
            return
        self.clear_results()
        self.start_all_btn.setEnabled(False)
        self.pending = list(self.pairs)
        self.progress_bar.setRange(0, len(self.pairs)); self.progress_bar.setValue(0)
        self._log(f"--- Starting full backtest for {len(self.pairs)} pairs (max concurrent {MAX_CONCURRENT_WORKERS}) ---")
        for _ in range(min(MAX_CONCURRENT_WORKERS, len(self.pending))):
            self._start_next_worker()

    def _start_next_worker(self):
        if not self.pending:
            return
        pair = self.pending.pop(0)
        worker = BacktestWorker(pair, self.capital_input.value(), CRYPTO_DATA_FOLDER, self.days.value())
        worker.update_status.connect(self._log)
        worker.finished_pair.connect(self.on_worker_finished)
        worker.update_result.connect(self.update_result_table)
        self.active_workers[pair] = worker
        worker.start()
        self._log(f"[BT] Worker started for {pair}. Active workers: {len(self.active_workers)}")

    def stop_all_backtests(self):
        for w in list(self.active_workers.values()):
            w.stop()
        self.pending = []
        self._log("--- Stop signal sent to all active backtests ---")

    def on_worker_finished(self, symbol: str, trades: List[TradeLog]):
        try:
            # Add the trades from the finished worker to the master list
            self.all_trades_master_log.extend(trades)

            if symbol in self.active_workers:
                del self.active_workers[symbol]
            self.completed_workers += 1
            self.progress_bar.setValue(self.completed_workers)
            self._log(f"[BT] Worker finished for {symbol}. Completed {self.completed_workers}/{len(self.pairs)}")
            
            if self.pending:
                QTimer.singleShot(200, self._start_next_worker)
            elif not self.active_workers:
                self.start_all_btn.setEnabled(True)
                self._log("--- Full backtest complete ---")
                self._add_cumulative_row()
                self._export_daily_equity_usage() # New function call
        except Exception:
            logger.exception("Error in on_worker_finished")

    def _export_daily_equity_usage(self):
        if not self.all_trades_master_log:
            self._log("No trades were made, skipping daily equity usage export.")
            return

        try:
            self._log("Exporting daily equity usage to CSV...")
            # Convert the list of TradeLog objects to a DataFrame
            df = pd.DataFrame(self.all_trades_master_log)
            
            # Ensure 'entry_time' is a datetime object and extract the date part
            df['entry_time'] = pd.to_datetime(df['entry_time'])
            df['date'] = df['entry_time'].dt.date

            # Group by date and sum the equity used
            daily_summary = df.groupby('date')['equity_used'].sum().reset_index()
            daily_summary.rename(columns={'date': 'Date', 'equity_used': 'Total Equity Used'}, inplace=True)
            
            # Save to CSV
            output_path = os.path.join(SCRIPT_DIR, "daily_equity_usage.csv")
            daily_summary.to_csv(output_path, index=False)
            self._log(f"Successfully exported daily equity usage to: {output_path}")

        except Exception as e:
            self._log(f"Failed to export daily equity usage CSV: {e}")
            logger.exception("Error during CSV export")

    def _add_cumulative_row(self):
        r = self.table.rowCount(); self.table.insertRow(r)
        bold_font = QFont(); bold_font.setBold(True)
        cumulative_win_rate = (self.cumulative_wins / self.cumulative_trades * 100) if self.cumulative_trades > 0 else 0.0
        initial_capital_total = self.capital_input.value() * self.completed_workers if self.completed_workers > 0 else 0
        cumulative_roi = (self.cumulative_pnl / initial_capital_total * 100) if initial_capital_total > 0 else 0.0
        items = [
            "CUMULATIVE TOTAL",
            f"${self.cumulative_pnl:.2f}",
            f"{cumulative_roi:.2f}%",
            str(self.cumulative_trades),
            str(self.cumulative_wins),
            f"{cumulative_win_rate:.2f}%",
            f"${self.cumulative_fees:.2f}"
        ]
        for i, text in enumerate(items):
            item = QTableWidgetItem(text); item.setFont(bold_font); self.table.setItem(r, i, item)

    def update_result_table(self, symbol: str, pnl: float, roi: float, trades: int, win_rate: float, total_equity_used: float, total_fees: float):
        self.cumulative_pnl += pnl
        self.cumulative_trades += trades
        self.cumulative_equity_used += total_equity_used
        self.cumulative_fees += total_fees
        wins = int(round(trades * (win_rate / 100.0)))
        self.cumulative_wins += wins
        self.cumulative_pnl_lbl.setText(f"Cumulative Session PnL: ${self.cumulative_pnl:.2f}")

        r = self.table.rowCount(); self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(symbol))
        self.table.setItem(r, 1, QTableWidgetItem(f"{pnl:.2f}"))
        self.table.setItem(r, 2, QTableWidgetItem(f"{roi:.2f}%"))
        self.table.setItem(r, 3, QTableWidgetItem(str(trades)))
        self.table.setItem(r, 4, QTableWidgetItem(str(wins)))
        self.table.setItem(r, 5, QTableWidgetItem(f"{win_rate:.2f}%"))
        self.table.setItem(r, 6, QTableWidgetItem(f"{total_fees:.2f}"))

    def clear_results(self):
        self.table.setRowCount(0)
        self._reset_cumulative_stats()
        self.cumulative_pnl_lbl.setText("Cumulative Session PnL: $0.00")
        self._log("Cleared backtest results.")

# ==============================================================================
# NEW: LiveTradingTab class
# ==============================================================================
class LiveTradingTab(QWidget):
    log_signal = pyqtSignal(str)

    def __init__(self, pairs: List[str]):
        super().__init__()
        self.pairs = pairs
        self.pair_configs: Dict[str, PairConfig] = {}
        self.live_worker = None
        self.init_pair_configs()
        self.setup_ui()

    def init_pair_configs(self):
        """Initialize pair configurations with default values"""
        for pair in self.pairs:
            self.pair_configs[pair] = PairConfig(symbol=pair, enabled=True, amount=300.0)

    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Trading mode selection
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Trading Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(TradingMode.PAPER.value, TradingMode.PAPER)
        self.mode_combo.addItem(TradingMode.LIVE.value, TradingMode.LIVE)
        mode_layout.addWidget(self.mode_combo)
        mode_layout.addStretch()
        
        # Start/Stop buttons
        self.start_btn = QPushButton("Start Trading")
        self.stop_btn = QPushButton("Stop Trading")
        self.stop_btn.setEnabled(False)
        mode_layout.addWidget(self.start_btn)
        mode_layout.addWidget(self.stop_btn)
        
        layout.addLayout(mode_layout)
        
        # Pairs configuration section
        pairs_label = QLabel(f"Trading Pairs Configuration ({len(self.pairs)} pairs from pairs - Copy.txt):")
        pairs_label.setFont(QFont("", 10, QFont.Bold))
        layout.addWidget(pairs_label)
        
        # Create scrollable area for pairs
        scroll_area = QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        
        # Headers
        header_frame = QFrame()
        header_layout = QGridLayout(header_frame)
        header_layout.addWidget(QLabel("Enabled"), 0, 0)
        header_layout.addWidget(QLabel("Pair"), 0, 1)
        header_layout.addWidget(QLabel("Amount (USDT)"), 0, 2)
        header_frame.setStyleSheet("QFrame { background-color: #f0f0f0; }")
        scroll_layout.addWidget(header_frame)
        
        # Create UI elements for each pair
        self.pair_widgets = {}
        for i, pair in enumerate(self.pairs):
            frame = QFrame()
            pair_layout = QGridLayout(frame)
            
            # Enable/disable checkbox
            enabled_cb = QCheckBox()
            enabled_cb.setChecked(True)
            enabled_cb.stateChanged.connect(lambda state, p=pair: self.update_pair_enabled(p, state == Qt.Checked))
            
            # Pair label
            pair_label = QLabel(pair)
            
            # Amount input
            amount_input = QDoubleSpinBox()
            amount_input.setRange(0.0, 100000.0)
            amount_input.setValue(300.0)
            amount_input.setDecimals(2)
            amount_input.valueChanged.connect(lambda value, p=pair: self.update_pair_amount(p, value))
            
            pair_layout.addWidget(enabled_cb, 0, 0)
            pair_layout.addWidget(pair_label, 0, 1)
            pair_layout.addWidget(amount_input, 0, 2)
            
            if i % 2 == 0:
                frame.setStyleSheet("QFrame { background-color: #f8f8f8; }")
            
            scroll_layout.addWidget(frame)
            
            self.pair_widgets[pair] = {
                'enabled': enabled_cb,
                'amount': amount_input,
                'frame': frame
            }
        
        scroll_layout.addStretch()
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setMaximumHeight(400)
        layout.addWidget(scroll_area)
        
        # Status and controls
        status_layout = QHBoxLayout()
        self.status_label = QLabel("Status: Ready")
        status_layout.addWidget(self.status_label)
        status_layout.addStretch()
        
        # Bulk actions
        bulk_layout = QHBoxLayout()
        bulk_layout.addWidget(QLabel("Bulk Actions:"))
        
        enable_all_btn = QPushButton("Enable All")
        disable_all_btn = QPushButton("Disable All")
        set_amount_btn = QPushButton("Set All Amounts")
        self.bulk_amount_input = QDoubleSpinBox()
        self.bulk_amount_input.setRange(0.0, 100000.0)
        self.bulk_amount_input.setValue(300.0)
        self.bulk_amount_input.setDecimals(2)
        
        enable_all_btn.clicked.connect(self.enable_all_pairs)
        disable_all_btn.clicked.connect(self.disable_all_pairs)
        set_amount_btn.clicked.connect(self.set_all_amounts)
        
        bulk_layout.addWidget(enable_all_btn)
        bulk_layout.addWidget(disable_all_btn)
        bulk_layout.addWidget(set_amount_btn)
        bulk_layout.addWidget(self.bulk_amount_input)
        bulk_layout.addStretch()
        
        layout.addLayout(status_layout)
        layout.addLayout(bulk_layout)
        
        # Connect signals
        self.start_btn.clicked.connect(self.start_trading)
        self.stop_btn.clicked.connect(self.stop_trading)

    def update_pair_enabled(self, pair: str, enabled: bool):
        """Update pair enabled status"""
        if pair in self.pair_configs:
            self.pair_configs[pair].enabled = enabled
            self.update_start_button_state()

    def update_pair_amount(self, pair: str, amount: float):
        """Update pair amount"""
        if pair in self.pair_configs:
            self.pair_configs[pair].amount = amount
            self.update_start_button_state()

    def update_start_button_state(self):
        """Enable/disable start button based on configuration"""
        valid_pairs = [config for config in self.pair_configs.values() 
                      if config.enabled and config.amount > 0]
        self.start_btn.setEnabled(len(valid_pairs) > 0 and self.live_worker is None)

    def enable_all_pairs(self):
        """Enable all pairs"""
        for pair, widgets in self.pair_widgets.items():
            widgets['enabled'].setChecked(True)

    def disable_all_pairs(self):
        """Disable all pairs"""
        for pair, widgets in self.pair_widgets.items():
            widgets['enabled'].setChecked(False)

    def set_all_amounts(self):
        """Set all amounts to bulk amount value"""
        amount = self.bulk_amount_input.value()
        for pair, widgets in self.pair_widgets.items():
            widgets['amount'].setValue(amount)

    def start_trading(self):
        """Start live/paper trading"""
        try:
            # Get enabled pairs with valid amounts
            valid_configs = [config for config in self.pair_configs.values() 
                           if config.enabled and config.amount > 0]
            
            if not valid_configs:
                QMessageBox.warning(self, "No Valid Pairs", 
                                  "Please enable at least one pair with amount > 0")
                return
            
            # Get selected trading mode
            trading_mode = self.mode_combo.currentData()
            
            # Confirm live trading
            if trading_mode == TradingMode.LIVE:
                reply = QMessageBox.question(
                    self, "Confirm Live Trading", 
                    "Are you sure you want to start LIVE TRADING with real money?\n"
                    f"This will trade on {len(valid_configs)} pairs.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No
                )
                if reply != QMessageBox.Yes:
                    return
            
            # Create and start worker
            self.live_worker = LiveTradeWorker(valid_configs, trading_mode)
            self.live_worker.update_status.connect(self._log)
            self.live_worker.finished.connect(self.on_trading_finished)
            
            self.live_worker.start()
            
            # Update UI
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText(f"Status: {trading_mode.value} Running")
            
            self._log(f"--- Started {trading_mode.value} for {len(valid_configs)} pairs ---")
            
        except Exception as e:
            self._log(f"Error starting trading: {e}")
            QMessageBox.critical(self, "Error", f"Failed to start trading: {e}")

    def stop_trading(self):
        """Stop trading"""
        if self.live_worker:
            self.live_worker.stop()
            self._log("--- Stop signal sent to trading worker ---")

    def on_trading_finished(self):
        """Handle trading worker finished"""
        self.live_worker = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Status: Stopped")
        self.update_start_button_state()
        self._log("--- Trading stopped ---")

    def _log(self, msg: str):
        """Emit log message"""
        self.log_signal.emit(msg)
        logger.info(msg)

# ==============================================================================
# Enhanced MainWindow with TabWidget
# ==============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crypto Trader — SMC Strategy with Backtesting & Live Trading")
        self.resize(1400, 900)
        
        # Main widget and layout
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        
        # Create splitter for tabs and log
        splitter = QSplitter(Qt.Vertical)
        
        # Load pairs from file
        pairs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairs - Copy.txt')
        pairs = load_pairs(pairs_path)
        if not pairs:
            logger.warning("pairs - Copy.txt not found, using default list.")
            pairs = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
        
        # Create tab widget
        self.tab_widget = QTabWidget()
        
        # Create tabs
        self.backtest_tab = BacktestTab([pair.replace('USDT', '/USDT') for pair in pairs])  # Convert format for backtest
        self.live_trading_tab = LiveTradingTab(pairs)  # Keep original format for live trading
        
        # Add tabs
        self.tab_widget.addTab(self.backtest_tab, "Backtesting")
        self.tab_widget.addTab(self.live_trading_tab, "Live Trading")
        
        # Create shared log
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(250)
        
        # Add to splitter
        splitter.addWidget(self.tab_widget)
        splitter.addWidget(self.log)
        splitter.setSizes([650, 250])
        
        # Add to main layout
        main_layout.addWidget(splitter)
        self.setCentralWidget(main_widget)
        
        # Connect log signals from both tabs
        self.backtest_tab.log_signal.connect(self.append_log)
        self.live_trading_tab.log_signal.connect(self.append_log)
        
        # Initial log message
        self.append_log(f"Application started with {len(pairs)} pairs loaded from pairs - Copy.txt")

    def append_log(self, msg: str):
        """Append message to shared log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log.append(f"[{timestamp}] {msg}")
        
        # Auto-scroll to bottom
        scrollbar = self.log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def closeEvent(self, event):
        """Handle application close"""
        self.append_log("Closing application, stopping all active operations...")
        
        # Stop backtest operations
        self.backtest_tab.stop_all_backtests()
        
        # Stop live trading
        if self.live_trading_tab.live_worker:
            self.live_trading_tab.stop_trading()
        
        time.sleep(0.5)
        
        # Wait for backtest workers to finish
        for w in list(self.backtest_tab.active_workers.values()):
            w.wait(1000)
        
        # Wait for live trading worker to finish
        if self.live_trading_tab.live_worker:
            self.live_trading_tab.live_worker.wait(2000)
        
        self.append_log("All operations stopped. Exiting.")
        event.accept()

# ==============================================================================
# Application Entry Point
# ==============================================================================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyleSheet("""
        QTabWidget::pane {
            border: 1px solid #cccccc;
            background-color: white;
        }
        
        QTabBar::tab {
            background-color: #f0f0f0;
            border: 1px solid #cccccc;
            padding: 8px 16px;
            margin-right: 2px;
        }
        
        QTabBar::tab:selected {
            background-color: white;
            border-bottom: 1px solid white;
        }
        
        QTabBar::tab:hover {
            background-color: #e0e0e0;
        }
    """)
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Run application

    sys.exit(app.exec_())
