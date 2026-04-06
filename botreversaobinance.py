import os
import time
import math
import traceback
from datetime import datetime

import ccxt
import pandas as pd
import numpy as np

# =========================================================
# CONFIGURAÇÕES GERAIS
#API Key

#Chave Secreta:

# =========================================================
SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "DOGE/USDT",
    "TRX/USDT",
    "AVAX/USDT",
    "LINK/USDT",
]

TIMEFRAMES = ["5m", "15m", "1h"]
LIMIT = 300

RSI_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
DIVERGENCE_LOOKBACK = 80

SCAN_LOOP_SECONDS = 60
POSITION_CHECK_SECONDS = 5

TRADE_NOTIONAL_BRL = 100.0

# True = só simula
# False = opera de verdade
DRY_RUN = False

# =========================================================
# API BINANCE
# =========================================================
API_KEY = os.getenv("BINANCE_API_KEY", "COLOQUE AQUI")
API_SECRET = os.getenv("BINANCE_API_SECRET", "COLOQUE AQUI")

exchange = ccxt.binance({
    "apiKey": API_KEY,
    "secret": API_SECRET,
    "enableRateLimit": True,
    "options": {
        "defaultType": "spot",
    },
})

# =========================================================
# UTILITÁRIOS
# =========================================================
def log(msg: str):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

def floor_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor(value / step) * step

def get_usdtbrl_price() -> float:
    candidates = ["USDT/BRL", "USDC/BRL", "BUSD/BRL"]
    for sym in candidates:
        try:
            ticker = exchange.fetch_ticker(sym)
            last = ticker.get("last")
            if last and last > 0:
                return float(last)
        except Exception:
            continue
    raise RuntimeError("Não consegui obter cotação USDT/BRL na Binance.")

def brl_to_usdt(brl_amount: float) -> float:
    usdtbrl = get_usdtbrl_price()
    return brl_amount / usdtbrl

def get_market(symbol: str):
    exchange.load_markets()
    if symbol not in exchange.markets:
        raise RuntimeError(f"Símbolo não encontrado: {symbol}")
    return exchange.markets[symbol]

def get_symbol_last_price(symbol: str) -> float:
    ticker = exchange.fetch_ticker(symbol)
    return float(ticker["last"])

def get_base_free_balance(symbol: str) -> float:
    base = symbol.split("/")[0]
    balance = exchange.fetch_balance()
    return float(balance["free"].get(base, 0.0))

def round_amount_for_symbol(symbol: str, amount: float) -> float:
    market = get_market(symbol)

    if "precision" in market and market["precision"].get("amount") is not None:
        return float(exchange.amount_to_precision(symbol, amount))

    step = None
    filters = market.get("info", {}).get("filters", [])
    for f in filters:
        if f.get("filterType") == "LOT_SIZE":
            step = float(f.get("stepSize", 0))
            break

    if step:
        amount = floor_to_step(amount, step)
    return float(amount)

def validate_min_notional(symbol: str, amount: float, price: float) -> bool:
    market = get_market(symbol)
    notional = amount * price
    filters = market.get("info", {}).get("filters", [])

    for f in filters:
        if f.get("filterType") in ("MIN_NOTIONAL", "NOTIONAL"):
            min_notional = float(f.get("minNotional", 0) or 0)
            if min_notional > 0 and notional < min_notional:
                return False
    return True

# =========================================================
# DADOS E INDICADORES
# =========================================================
def fetch_real_ohlcv(symbol, timeframe="1h", limit=300):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    df = pd.DataFrame(
        ohlcv,
        columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.astype({
        "open": float,
        "high": float,
        "low": float,
        "close": float,
        "volume": float,
    })
    return df

def calculate_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def calculate_bollinger(df, period=20, std_mult=2):
    df["bb_mid"] = df["close"].rolling(period).mean()
    df["bb_std"] = df["close"].rolling(period).std()
    df["bb_upper"] = df["bb_mid"] + std_mult * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - std_mult * df["bb_std"]
    return df

def detect_pivots(df, left=3, right=3):
    df["pivot_low"] = False
    df["pivot_high"] = False

    for i in range(left, len(df) - right):
        low_slice = df["low"].iloc[i-left:i+right+1]
        high_slice = df["high"].iloc[i-left:i+right+1]

        if df["low"].iloc[i] == low_slice.min():
            df.loc[df.index[i], "pivot_low"] = True

        if df["high"].iloc[i] == high_slice.max():
            df.loc[df.index[i], "pivot_high"] = True

    return df

def bullish_divergence(df, lookback=80):
    recent = df.tail(lookback)
    lows = recent[recent["pivot_low"]]

    if len(lows) < 2:
        return False

    p1 = lows.iloc[-2]
    p2 = lows.iloc[-1]

    price_makes_lower_low = p2["low"] < p1["low"]
    rsi_makes_higher_low = p2["rsi"] > p1["rsi"]

    return price_makes_lower_low and rsi_makes_higher_low

def bearish_divergence(df, lookback=80):
    recent = df.tail(lookback)
    highs = recent[recent["pivot_high"]]

    if len(highs) < 2:
        return False

    p1 = highs.iloc[-2]
    p2 = highs.iloc[-1]

    price_makes_higher_high = p2["high"] > p1["high"]
    rsi_makes_lower_high = p2["rsi"] < p1["rsi"]

    return price_makes_higher_high and rsi_makes_lower_high

def bullish_exhaustion_candle(row):
    body = abs(row["close"] - row["open"])
    candle_range = row["high"] - row["low"]
    if candle_range == 0:
        return False

    lower_wick = min(row["open"], row["close"]) - row["low"]
    upper_wick = row["high"] - max(row["open"], row["close"])

    return (
        row["close"] > row["open"] and
        lower_wick > body * 1.5 and
        lower_wick > upper_wick and
        body / candle_range < 0.5
    )

def bearish_exhaustion_candle(row):
    body = abs(row["close"] - row["open"])
    candle_range = row["high"] - row["low"]
    if candle_range == 0:
        return False

    upper_wick = row["high"] - max(row["open"], row["close"])
    lower_wick = min(row["open"], row["close"]) - row["low"]

    return (
        row["close"] < row["open"] and
        upper_wick > body * 1.5 and
        upper_wick > lower_wick and
        body / candle_range < 0.5
    )

def prepare_dataframe(symbol, timeframe, limit):
    df = fetch_real_ohlcv(symbol, timeframe, limit)
    df["rsi"] = calculate_rsi(df["close"], RSI_PERIOD)
    df = calculate_bollinger(df, BB_PERIOD, BB_STD)
    df = detect_pivots(df, PIVOT_LEFT, PIVOT_RIGHT)
    return df

def generate_signal(df):
    last = df.iloc[-2]
    closed_df = df.iloc[:-1]

    at_lower_band = last["close"] <= last["bb_lower"]
    at_upper_band = last["close"] >= last["bb_upper"]

    rsi_oversold = last["rsi"] < 30
    rsi_overbought = last["rsi"] > 70

    bull_div = bullish_divergence(closed_df, DIVERGENCE_LOOKBACK)
    bear_div = bearish_divergence(closed_df, DIVERGENCE_LOOKBACK)

    bull_exhaustion = bullish_exhaustion_candle(last)
    bear_exhaustion = bearish_exhaustion_candle(last)

    buy_conditions = {
        "band": at_lower_band,
        "rsi": rsi_oversold,
        "divergence": bull_div,
        "exhaustion": bull_exhaustion,
    }

    sell_conditions = {
        "band": at_upper_band,
        "rsi": rsi_overbought,
        "divergence": bear_div,
        "exhaustion": bear_exhaustion,
    }

    buy_score = sum(buy_conditions.values())
    sell_score = sum(sell_conditions.values())

    return {
        "timestamp": last["timestamp"],
        "close": float(last["close"]),
        "rsi": float(last["rsi"]),
        "bb_mid": float(last["bb_mid"]),
        "bb_upper": float(last["bb_upper"]),
        "bb_lower": float(last["bb_lower"]),
        "buy_conditions": buy_conditions,
        "sell_conditions": sell_conditions,
        "buy_score": buy_score,
        "sell_score": sell_score,
        "buy_signal": buy_score == 4,
        "sell_signal": sell_score == 4,
    }

# =========================================================
# EXECUÇÃO DE TRADE
# =========================================================
def place_market_buy_with_quote(symbol: str, quote_usdt: float):
    if DRY_RUN:
        last_price = get_symbol_last_price(symbol)
        estimated_amount = quote_usdt / last_price
        estimated_amount = round_amount_for_symbol(symbol, estimated_amount)
        return {
            "dry_run": True,
            "symbol": symbol,
            "side": "buy",
            "quote_usdt": quote_usdt,
            "amount": estimated_amount,
            "price": last_price,
        }

    order = exchange.create_order(
        symbol=symbol,
        type="market",
        side="buy",
        amount=None,
        price=None,
        params={"quoteOrderQty": float(f"{quote_usdt:.2f}")},
    )
    return order

def place_market_sell_amount(symbol: str, amount: float):
    amount = round_amount_for_symbol(symbol, amount)
    if amount <= 0:
        raise RuntimeError(f"Quantidade inválida para venda: {amount}")

    if DRY_RUN:
        last_price = get_symbol_last_price(symbol)
        return {
            "dry_run": True,
            "symbol": symbol,
            "side": "sell",
            "amount": amount,
            "price": last_price,
        }

    order = exchange.create_order(
        symbol=symbol,
        type="market",
        side="sell",
        amount=amount,
        price=None,
        params={}
    )
    return order

def extract_filled_buy_info(symbol: str, buy_order: dict, fallback_quote_usdt: float):
    if buy_order.get("dry_run"):
        entry_price = float(buy_order["price"])
        amount = float(buy_order["amount"])
        cost = amount * entry_price
        return amount, entry_price, cost

    amount = float(buy_order.get("filled") or buy_order.get("amount") or 0.0)
    cost = float(buy_order.get("cost") or fallback_quote_usdt)

    avg = buy_order.get("average")
    if avg is not None:
        entry_price = float(avg)
    else:
        if amount > 0 and cost > 0:
            entry_price = cost / amount
        else:
            entry_price = get_symbol_last_price(symbol)

    if amount <= 0:
        amount = get_base_free_balance(symbol)

    return amount, entry_price, cost

def open_position_from_signal(symbol: str, signal: dict):
    quote_usdt = brl_to_usdt(TRADE_NOTIONAL_BRL)
    bb_mid = float(signal["bb_mid"])

    log(f"{symbol} | sinal BUY 4/4 detectado | alvo de compra ≈ R${TRADE_NOTIONAL_BRL:.2f} ({quote_usdt:.2f} USDT)")
    log(f"{symbol} | média da Bollinger no sinal = {bb_mid:.8f}")

    buy_order = place_market_buy_with_quote(symbol, quote_usdt)
    amount, entry_price, cost = extract_filled_buy_info(symbol, buy_order, quote_usdt)

    if amount <= 0:
        raise RuntimeError("Compra executada, mas não consegui determinar a quantidade comprada.")

    amount = round_amount_for_symbol(symbol, amount)

    if not validate_min_notional(symbol, amount, entry_price):
        raise RuntimeError("A posição ficou abaixo do mínimo notional do símbolo.")

    # =========================
    # NOVA LÓGICA DE TP/SL
    # TP = média da Bollinger do candle de sinal
    # SL = mesma distância percentual/absoluta do TP
    # =========================
    take_profit = bb_mid

    if take_profit <= entry_price:
        raise RuntimeError(
            f"Take profit inválido para compra: bb_mid={take_profit:.8f} <= entry={entry_price:.8f}"
        )

    gain_distance = take_profit - entry_price
    stop_loss = entry_price - gain_distance

    if stop_loss <= 0:
        raise RuntimeError(
            f"Stop loss inválido: entry={entry_price:.8f}, tp={take_profit:.8f}, sl={stop_loss:.8f}"
        )

    risk_reward_pct = (gain_distance / entry_price) * 100

    log(
        f"POSIÇÃO ABERTA | {symbol} | amount={amount} | "
        f"entry={entry_price:.8f} | cost≈{cost:.2f} USDT | "
        f"TP(bb_mid)={take_profit:.8f} | SL(simétrico)={stop_loss:.8f} | "
        f"distância={risk_reward_pct:.2f}%"
    )

    return {
        "symbol": symbol,
        "amount": amount,
        "entry_price": entry_price,
        "take_profit": take_profit,
        "stop_loss": stop_loss,
        "opened_at": datetime.now(),
        "bb_mid_signal": bb_mid,
    }

def monitor_position_until_exit(position: dict):
    symbol = position["symbol"]
    amount = position["amount"]
    entry_price = position["entry_price"]
    tp = position["take_profit"]
    sl = position["stop_loss"]

    log(f"Monitorando posição em {symbol}...")

    while True:
        try:
            current_price = get_symbol_last_price(symbol)
            pnl_pct = ((current_price / entry_price) - 1) * 100

            log(
                f"{symbol} | preço={current_price:.8f} | "
                f"entry={entry_price:.8f} | pnl={pnl_pct:.2f}% | "
                f"TP={tp:.8f} | SL={sl:.8f}"
            )

            if current_price >= tp:
                log(f"{symbol} | TAKE PROFIT acionado ao tocar/ultrapassar a média da Bollinger")
                sell_order = place_market_sell_amount(symbol, amount)
                log(f"{symbol} | posição encerrada no gain | ordem={sell_order}")
                return {"exit_reason": "take_profit_bb_mid", "exit_price": current_price, "order": sell_order}

            if current_price <= sl:
                log(f"{symbol} | STOP LOSS acionado")
                sell_order = place_market_sell_amount(symbol, amount)
                log(f"{symbol} | posição encerrada no loss | ordem={sell_order}")
                return {"exit_reason": "stop_loss_symmetric", "exit_price": current_price, "order": sell_order}

            time.sleep(POSITION_CHECK_SECONDS)

        except Exception as e:
            log(f"Erro ao monitorar posição em {symbol}: {e}")
            time.sleep(POSITION_CHECK_SECONDS)

# =========================================================
# SCANNER
# =========================================================
def format_conditions(conditions):
    return (
        f"band={conditions['band']} | "
        f"rsi={conditions['rsi']} | "
        f"div={conditions['divergence']} | "
        f"exh={conditions['exhaustion']}"
    )

def analyze_symbol(symbol, timeframe):
    df = prepare_dataframe(symbol, timeframe, LIMIT)
    signal = generate_signal(df)

    close = signal["close"]
    rsi = signal["rsi"]

    if signal["buy_signal"]:
        log(f"✅ BUY SIGNAL | {symbol} | {timeframe} | close={close:.8f} | rsi={rsi:.2f} | bb_mid={signal['bb_mid']:.8f}")
        log(f"   BUY conditions: {format_conditions(signal['buy_conditions'])}")
        return {"symbol": symbol, "timeframe": timeframe, "signal": signal, "action": "buy"}

    if signal["sell_signal"]:
        log(f"🔻 SELL SIGNAL | {symbol} | {timeframe} | close={close:.8f} | rsi={rsi:.2f} | ignorado no modo spot")
        log(f"   SELL conditions: {format_conditions(signal['sell_conditions'])}")
        return {"symbol": symbol, "signal": signal, "action": None}

    dominant_side = "BUY" if signal["buy_score"] >= signal["sell_score"] else "SELL"
    dominant_score = max(signal["buy_score"], signal["sell_score"])

    if dominant_side == "BUY":
        log(f"ℹ {symbol} | {timeframe} | score BUY {dominant_score}/4 | close={close:.8f} | rsi={rsi:.2f}")
        log(f"   BUY conditions: {format_conditions(signal['buy_conditions'])}")
    else:
        log(f"ℹ {symbol} | {timeframe} | score SELL {dominant_score}/4 | close={close:.8f} | rsi={rsi:.2f}")
        log(f"   SELL conditions: {format_conditions(signal['sell_conditions'])}")

    return {"symbol": symbol, "signal": signal, "action": None}

def scan_for_entry():
    log("=" * 100)
    log(f"SCAN INICIADO | timeframes={','.join(TIMEFRAMES)} | dry_run={DRY_RUN}")
    log("=" * 100)

    for symbol in SYMBOLS:
        for timeframe in TIMEFRAMES:
            try:
                result = analyze_symbol(symbol, timeframe)
                if result["action"] == "buy":
                    return result
                time.sleep(0.3)
            except Exception as e:
                log(f"❌ Erro ao analisar {symbol} em {timeframe}: {e}")
                traceback.print_exc()
                time.sleep(1)

    return None

# =========================================================
# LOOP PRINCIPAL
# =========================================================
def run_bot():
    exchange.load_markets()

    if not DRY_RUN:
        if not API_KEY or not API_SECRET:
            raise RuntimeError("Defina BINANCE_API_KEY e BINANCE_API_SECRET no ambiente para operar ao vivo.")

    while True:
        try:
            entry_result = scan_for_entry()

            if entry_result:
                symbol_to_trade = entry_result["symbol"]
                signal = entry_result["signal"]
                timeframe = entry_result.get("timeframe")

                position = open_position_from_signal(symbol_to_trade, signal)
                exit_info = monitor_position_until_exit(position)

                log(
                    f"Trade finalizado | símbolo={symbol_to_trade} | "
                    f"timeframe={timeframe or 'n/a'} | "
                    f"motivo={exit_info['exit_reason']} | "
                    f"preço_saida={exit_info['exit_price']:.8f}"
                )
                log("Voltando ao scanner...\n")
                time.sleep(2)
            else:
                log(f"Nenhum BUY 4/4 encontrado. Novo scan em {SCAN_LOOP_SECONDS}s.\n")
                time.sleep(SCAN_LOOP_SECONDS)

        except Exception as e:
            log(f"ERRO GERAL: {e}")
            traceback.print_exc()
            time.sleep(10)

if __name__ == "__main__":
    run_bot()
