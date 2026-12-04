#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Louie v2.0: 5x, only trend, TP 4% price (=margin +20%), SL 1% price (=margin -5%).
Risk: 5x amplifies PnL; no strategy guarantees stable profit. Backtest only.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

SYMBOL = "BTCUSDT"
INTERVAL = "4h"
DAYS = 365
INITIAL_EQUITY = 1000.0
LEVERAGE = 5.0
MARGIN_PCT = 0.20
TP_PCT = 0.04
SL_PCT = 0.01
ATR_PERIOD = 14
SWING_LEFT = 5
SWING_RIGHT = 3
EMA_FAST = 20
EMA_SLOW = 50
PULLBACK_MIN = 0.382
PULLBACK_MAX = 0.886
PULLBACK_MIN_BARS = 2
PULLBACK_MAX_BARS = 20
PIN_WICK_RATIO = 2.0
MAX_HOLD_BARS = 24
MIN_ATR_PCT = 0.003
MAX_ATR_PCT = 0.05
COOLDOWN_BARS = 6
FEE_RATE = 0.0004
SLIPPAGE = 0.0002
ALLOW_SHORT = True
WARMUP_BARS = 60

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
INTERVAL_MS = {"1h": 3600000, "4h": 14400000, "1d": 86400000}


def fetch_klines(symbol, interval, days):
    """Paginated fetch of recent closed klines; limit 1000 per call."""
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - int(days * 24 * 3600 * 1000)
    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"]
    all_rows = []
    cursor = start_ms
    step_ms = INTERVAL_MS.get(interval, 14400000)
    while cursor < end_ms:
        params = {"symbol": symbol, "interval": interval,
                  "startTime": cursor, "endTime": end_ms, "limit": 1000}
        raw = None
        last_err = None
        for base in BINANCE_ENDPOINTS:
            try:
                r = requests.get(base, params=params, timeout=20)
                r.raise_for_status()
                raw = r.json()
                if isinstance(raw, dict):
                    raise ValueError(str(raw)[:200])
                if not raw:
                    raise ValueError("empty")
                break
            except Exception as e:
                last_err = e
                raw = None
        if raw is None:
            raise RuntimeError(f"fetch {symbol} failed: {last_err}")
        all_rows.extend(raw)
        nxt = int(raw[-1][6]) + 1
        if nxt <= cursor:
            nxt = cursor + step_ms * 1000
        cursor = nxt
        if len(raw) < 1000:
            break
    if not all_rows:
        raise RuntimeError(f"fetch {symbol} empty")
    df = pd.DataFrame(all_rows, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["close_time"] <= end_ms]
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "volume"]]


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"]).sort_values("time").reset_index(drop=True)


def add_indicators(df):
    df = df.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    w = SWING_LEFT + SWING_RIGHT + 1
    roll_max = df["high"].rolling(w, center=True).max()
    roll_min = df["low"].rolling(w, center=True).min()
    df["swing_high"] = np.where(df["high"] == roll_max, df["high"], np.nan)
    df["swing_low"] = np.where(df["low"] == roll_min, df["low"], np.nan)
    df["swing_high"] = pd.Series(df["swing_high"]).shift(SWING_RIGHT)
    df["swing_low"] = pd.Series(df["swing_low"]).shift(SWING_RIGHT)
    return df


def bar_shape(o, h, l, c):
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    return body, upper, lower, h - l


def is_pin_bull(o, h, l, c):
    body, upper, lower, rng = bar_shape(o, h, l, c)
    return rng > 0 and c > o and lower >= PIN_WICK_RATIO * max(body, 1e-12) and lower >= 0.45 * rng and body <= 0.40 * rng


def is_pin_bear(o, h, l, c):
    body, upper, lower, rng = bar_shape(o, h, l, c)
    return rng > 0 and c < o and upper >= PIN_WICK_RATIO * max(body, 1e-12) and upper >= 0.45 * rng and body <= 0.40 * rng


def is_engulf_bull(o, h, l, c, po, pc):
    body, _, _, _ = bar_shape(o, h, l, c)
    return c > o and pc < po and c >= po and o <= pc and body >= 1.2 * abs(pc - po)


def is_engulf_bear(o, h, l, c, po, pc):
    body, _, _, _ = bar_shape(o, h, l, c)
    return c < o and pc > po and c <= po and o >= pc and body >= 1.2 * abs(pc - po)


def signal_type(i, df, direction):
    o, h, l, c = df.loc[i, ["open", "high", "low", "close"]]
    po, pc = df.loc[i - 1, ["open", "close"]]
    if direction == 1:
        if is_pin_bull(o, h, l, c):
            return "Pin Bar"
        if is_engulf_bull(o, h, l, c, po, pc):
            return "吞没"
        return None
    if is_pin_bear(o, h, l, c):
        return "Pin Bar"
    if is_engulf_bear(o, h, l, c, po, pc):
        return "吞没"
    return None


def backtest(df, initial_equity=INITIAL_EQUITY, margin_pct=MARGIN_PCT,
             leverage=LEVERAGE, tp_pct=TP_PCT, sl_pct=SL_PCT,
             allow_short=ALLOW_SHORT):
    """v2.0: trend-only, fixed 1% SL / 4% TP (price). Notional = equity*margin_pct*leverage.
    1R = notional * sl_pct (account loss on a stop)."""
    df = add_indicators(df)
    n = len(df)
    equity = float(initial_equity)
    position = 0
    pos_size = 0.0
    entry_price = 0.0
    stop_price = 0.0
    tp_price = 0.0
    entry_bar = -1
    entry_equity = float(initial_equity)
    entry_fee = 0.0
    notional = 0.0
    margin_used = 0.0
    risk_amount = 0.0
    last_exit_bar = -10 ** 9
    trades = []
    equity_curve = []
    swings = []
    seen_high, seen_low = set(), set()
    prev_trend = 0
    leg_low = leg_high = None
    leg_low_bar = leg_high_bar = -1
    funnel = {"bars": 0, "trend_ok": 0, "leg_ok": 0, "pullback_ok": 0,
              "ema_ok": 0, "signal_ok": 0, "entered": 0}

    def close_trade(i, exit_price_raw, exit_reason):
        nonlocal equity, position, pos_size
        direction = position
        adj = (exit_price_raw * (1 - SLIPPAGE) if direction == 1
               else exit_price_raw * (1 + SLIPPAGE))
        exit_fee = pos_size * abs(adj) * FEE_RATE
        pnl = direction * pos_size * (adj - entry_price) - entry_fee - exit_fee
        equity = entry_equity + pnl
        t = trades[-1]
        t.update({
            "exit_time": str(df.iloc[i]["time"]),
            "exit_price": round(float(adj), 2),
            "exit_reason": exit_reason,
            "hold_bars": int(i - entry_bar),
            "pnl": round(float(pnl), 2),
            "pnl_pct_equity": round(float(pnl / entry_equity * 100), 2),
            "r_multiple": round(float(pnl / risk_amount), 3) if risk_amount > 0 else None,
        })
        position, pos_size = 0, 0.0
        return pnl

    for i in range(n):
        row = df.iloc[i]
        if not pd.isna(row["swing_high"]) and i not in seen_high:
            seen_high.add(i)
            swings.append((i, float(row["swing_high"]), "high"))
        if not pd.isna(row["swing_low"]) and i not in seen_low:
            seen_low.add(i)
            swings.append((i, float(row["swing_low"]), "low"))
        if position != 0:
            held = i - entry_bar
            exit_price, exit_reason = None, None
            if position == 1:
                if float(row["low"]) <= stop_price:
                    exit_price, exit_reason = stop_price, "止损"
                elif float(row["high"]) >= tp_price:
                    exit_price, exit_reason = tp_price, "止盈"
            else:
                if float(row["high"]) >= stop_price:
                    exit_price, exit_reason = stop_price, "止损"
                elif float(row["low"]) <= tp_price:
                    exit_price, exit_reason = tp_price, "止盈"
            if exit_price is None and held >= MAX_HOLD_BARS:
                exit_price, exit_reason = float(row["close"]), "到期平仓"
            if exit_price is not None:
                close_trade(i, exit_price, exit_reason)
                last_exit_bar = i
                equity_curve.append(float(equity))
                continue
            mark = entry_equity + position * pos_size * (float(row["close"]) - entry_price) - entry_fee
            equity_curve.append(float(mark))
            continue
        equity_curve.append(float(equity))
        if i < WARMUP_BARS or i + 1 >= n:
            continue
        if i - last_exit_bar < COOLDOWN_BARS:
            continue
        atr = float(row["atr"])
        price = float(row["close"])
        if not (np.isfinite(atr) and atr > 0):
            continue
        atr_pct = atr / price
        if atr_pct < MIN_ATR_PCT or atr_pct > MAX_ATR_PCT:
            continue
        if len(swings) < 4:
            continue
        funnel["bars"] += 1
        highs = [s for s in swings if s[2] == "high"]
        lows = [s for s in swings if s[2] == "low"]
        if len(highs) < 2 or len(lows) < 2:
            continue
        last_h, prev_h = highs[-1][1], highs[-2][1]
        last_l, prev_l = lows[-1][1], lows[-2][1]
        if last_h > prev_h and last_l > prev_l:
            trend = 1
        elif last_h < prev_h and last_l < prev_l:
            trend = -1
        else:
            trend = 0
        if trend == 0:
            continue
        funnel["trend_ok"] += 1
        ema_trend = 1 if float(row["ema_fast"]) > float(row["ema_slow"]) else -1
        if trend != prev_trend:
            if trend == 1:
                leg_low, leg_low_bar = last_l, lows[-1][0]
                leg_high, leg_high_bar = last_l, lows[-1][0]
            elif trend == -1:
                leg_high, leg_high_bar = last_h, highs[-1][0]
                leg_low, leg_low_bar = last_h, highs[-1][0]
            prev_trend = trend
        if trend == 1 and leg_low is not None:
            if highs[-1][0] >= leg_low_bar and highs[-1][1] > leg_high:
                leg_high, leg_high_bar = highs[-1][1], highs[-1][0]
        elif trend == -1 and leg_high is not None:
            if lows[-1][0] >= leg_high_bar and lows[-1][1] < leg_low:
                leg_low, leg_low_bar = lows[-1][1], lows[-1][0]
        leg = None
        if trend == 1 and leg_low is not None and leg_high > leg_low:
            leg = (leg_low, leg_high, leg_low_bar, leg_high_bar, 1)
        elif trend == -1 and leg_high is not None and leg_high > leg_low:
            leg = (leg_low, leg_high, leg_low_bar, leg_high_bar, -1)
        if leg is None:
            continue
        funnel["leg_ok"] += 1
        leg_low_v, leg_high_v, low_bar, high_bar, _ = leg
        leg_size = leg_high_v - leg_low_v
        if leg_size <= atr:
            continue
        o, h, l, c = (float(row[x]) for x in ["open", "high", "low", "close"])
        if trend == 1:
            retrace = (leg_high_v - c) / leg_size
            pullback_bars = i - high_bar
        else:
            retrace = (c - leg_low_v) / leg_size
            pullback_bars = i - low_bar
        if not (PULLBACK_MIN <= retrace <= PULLBACK_MAX
                and PULLBACK_MIN_BARS <= pullback_bars <= PULLBACK_MAX_BARS):
            continue
        funnel["pullback_ok"] += 1
        if trend != ema_trend:
            continue
        funnel["ema_ok"] += 1
        sig = signal_type(i, df, trend)
        if not sig:
            continue
        funnel["signal_ok"] += 1
        entry_raw = float(df.iloc[i + 1]["open"])
        direction = trend
        if direction == -1 and not allow_short:
            continue
        entry_adj = entry_raw * (1 + SLIPPAGE) if direction == 1 else entry_raw * (1 - SLIPPAGE)
        if direction == 1:
            stop = entry_adj * (1 - sl_pct)
            tp = entry_adj * (1 + tp_pct)
        else:
            stop = entry_adj * (1 + sl_pct)
            tp = entry_adj * (1 - tp_pct)
        notional = equity * margin_pct * leverage
        size = notional / entry_adj
        margin_used = notional / leverage
        risk_amount = notional * sl_pct
        if size <= 0 or notional <= 0:
            continue
        funnel["entered"] += 1
        position = direction
        pos_size = float(size)
        entry_price = float(entry_adj)
        stop_price = float(stop)
        tp_price = float(tp)
        entry_bar = i + 1
        entry_equity = float(equity)
        entry_fee = float(size * entry_adj * FEE_RATE)
        trades.append({
            "setup": f"顺势回调+{sig}", "direction": "做多" if direction == 1 else "做空",
            "signal_time": str(row["time"]), "signal_close": round(c, 2),
            "entry_time": str(df.iloc[i + 1]["time"]), "entry_price": round(float(entry_adj), 2),
            "stop_price": round(float(stop), 2), "tp_price": round(float(tp), 2),
            "size": round(float(size), 6), "notional": round(float(notional), 2),
            "margin_used": round(float(margin_used), 2),
            "risk_amount": round(float(risk_amount), 2),
            "atr": round(float(atr), 2), "trend": int(trend),
            "exit_time": None, "exit_price": None, "exit_reason": "持仓中",
            "hold_bars": None, "pnl": None, "pnl_pct_equity": None, "r_multiple": None,
        })
    if position != 0 and trades:
        close_trade(n - 1, float(df.iloc[-1]["close"]), "回测结束平仓")
        equity_curve[-1] = float(equity)
    closed = [t for t in trades if t["pnl"] is not None]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    total_pnl = sum(t["pnl"] for t in closed)
    final_equity = initial_equity + total_pnl
    eq_curve = np.array(equity_curve, dtype=float)
    peak = np.maximum.accumulate(eq_curve)
    dd = (eq_curve - peak) / peak
    max_dd_pct = abs(float(dd.min())) if len(dd) else 0.0
    win_rate = len(wins) / len(closed) if closed else 0.0
    avg_win = float(np.mean([t["pnl"] for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t["pnl"] for t in losses])) if losses else 0.0
    profit_factor = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) if losses and sum(t["pnl"] for t in losses) != 0 else float("inf") if wins else 0.0
    avg_r = float(np.mean([t["r_multiple"] for t in closed])) if closed else 0.0
    max_losing_streak, cur = 0, 0
    for t in closed:
        cur = cur + 1 if t["pnl"] <= 0 else 0
        max_losing_streak = max(max_losing_streak, cur)
    by_reason = {}
    for t in closed:
        by_reason[t["exit_reason"]] = by_reason.get(t["exit_reason"], 0) + 1
    summary = {
        "version": "v2.0", "symbol": SYMBOL, "interval": INTERVAL,
        "leverage": leverage, "margin_pct": margin_pct,
        "tp_pct_price": tp_pct, "sl_pct_price": sl_pct,
        "data_start": str(df.iloc[0]["time"]),
        "data_end": str(df.iloc[-1]["time"]),
        "bars": int(n),
        "trade_start": str(df.iloc[WARMUP_BARS]["time"]),
        "initial_equity": initial_equity,
        "final_equity": round(float(final_equity), 2),
        "total_pnl": round(float(total_pnl), 2),
        "total_return_pct": round(float(total_pnl / initial_equity * 100), 2),
        "max_drawdown_pct": round(float(max_dd_pct * 100), 2),
        "trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(float(win_rate * 100), 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "profit_factor": round(float(profit_factor), 3) if np.isfinite(profit_factor) else None,
        "avg_r": round(avg_r, 3),
        "max_losing_streak": int(max_losing_streak),
        "expectancy_per_trade": round(float(total_pnl / len(closed)), 2) if closed else 0.0,
        "exit_by_reason": by_reason,
        "funnel": funnel,
    }
    return summary, trades, df, equity_curve


def main():
    global SYMBOL, INTERVAL
    ap = argparse.ArgumentParser(description="Louie v2.0 backtest (history only, not live)")
    ap.add_argument("--symbol", default=SYMBOL)
    ap.add_argument("--interval", default=INTERVAL)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--initial", type=float, default=INITIAL_EQUITY)
    ap.add_argument("--margin-pct", type=float, default=MARGIN_PCT)
    ap.add_argument("--leverage", type=float, default=LEVERAGE)
    ap.add_argument("--tp-pct", type=float, default=TP_PCT)
    ap.add_argument("--sl-pct", type=float, default=SL_PCT)
    ap.add_argument("--no-short", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out-trades", default=None)
    ap.add_argument("--out-summary", default=None)
    args = ap.parse_args()
    SYMBOL, INTERVAL = args.symbol, args.interval
    if args.csv:
        df = load_csv(args.csv)
        print(f"CSV: {args.csv}, {len(df)} bars")
    else:
        print(f"Fetching {args.symbol} {args.interval} ({args.days}d) ...")
        df = fetch_klines(args.symbol, args.interval, args.days)
        print(f"Got {len(df)} bars: {df.iloc[0]['time']} ~ {df.iloc[-1]['time']}")
    summary, trades, _, _ = backtest(
        df, initial_equity=args.initial, margin_pct=args.margin_pct,
        leverage=args.leverage, tp_pct=args.tp_pct, sl_pct=args.sl_pct,
        allow_short=not args.no_short)
    print("\n========== v2.0 (history only, no guarantee) ==========")
    print(f"Symbol: {summary['symbol']} / {summary['interval']}  lev {summary['leverage']}x  margin {summary['margin_pct']*100:.0f}%")
    print(f"TP {summary['tp_pct_price']*100:.1f}% price (margin +{summary['tp_pct_price']*summary['leverage']*100:.0f}%)  SL {summary['sl_pct_price']*100:.1f}% price (margin -{summary['sl_pct_price']*summary['leverage']*100:.0f}%)")
    print(f"Data: {summary['data_start']} ~ {summary['data_end']} ({summary['bars']} bars)")
    print(f"Initial: {summary['initial_equity']:.2f}  Final: {summary['final_equity']:.2f}  PnL: {summary['total_pnl']:.2f} ({summary['total_return_pct']:.2f}%)")
    print(f"MaxDD: {summary['max_drawdown_pct']:.2f}%  Trades: {summary['trades']} (W {summary['wins']} / L {summary['losses']})")
    print(f"Win rate: {summary['win_rate_pct']:.2f}%  Avg win/loss: {summary['avg_win']:.2f} / {summary['avg_loss']:.2f}")
    print(f"Profit factor: {summary['profit_factor']}  Avg R: {summary['avg_r']}  Expectancy: {summary['expectancy_per_trade']:.2f}")
    print(f"Max losing streak: {summary['max_losing_streak']}  Exit: {summary['exit_by_reason']}")
    print(f"Funnel: {summary['funnel']}")
    print("========================================================")
    for t in trades:
        print(f"{t['signal_time'][:16]} {t['direction']}{t['setup']} in {t['entry_price']} sl {t['stop_price']} tp {t['tp_price']} out {t['exit_price']} ({t['exit_reason']}) pnl {t['pnl']} ({t['r_multiple']}R)")
    if args.out_trades:
        pd.DataFrame(trades).to_csv(args.out_trades, index=False)
        print(f"Trades saved: {args.out_trades}")
    if args.out_summary:
        with open(args.out_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Summary saved: {args.out_summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
