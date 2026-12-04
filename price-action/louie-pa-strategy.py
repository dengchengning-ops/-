#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Louie 价格行为策略（Al Brooks 体系中文版）——可执行回测程序
================================================================
来源说明（已查证，未看完整视频音频，只看频道页、标题与公开学习路径）：
  * 频道：YouTube @louiepriceaction，中文名 方方土 PriceAction
  * 频道简介原文要点：Louie 是 Al Brooks 视频课的中文翻译，也是一名职业
    价格行为交易员；主要交易 ES / GC / CL 期货与美股期权策略，2024 年 9 月
    起也交易 A 股，账户与交易记录全程公开；频道通过实盘交易分享 Al Brooks
    价格行为学的知识与实战应用，大部分是 ES 日内交易，但方法适用于任何
    品种与时间周期。
  * 频道公开的系列（标题来自频道页，2026-12-05 抓取）：
    踏上交易之路(1)-(9)：交易理念、止损（上/中/下，三集）、仓位管理、
    各类订单及其用法、入场规则、小账户实验；
    突破专题(1)假突破（35.6 万播放，全频道最高）、(2)真突破、
    (3)第二段陷阱 2nd Leg Trap、(4)突破回测、(5)惊喜K线；
    信号K线 & 入场(1)(2)(3)；顺势交易：回调 & 数K线；
    止盈目标位(1) Measured Move（量度目标）；订单类型和应用。
  * 体系来源：Louie 的方法 = Al Brooks 价格行为学中文讲解。
    另见公开学习路径整理（TradingRight 视频库、yuhang-cui 学习笔记）：
    市场周期四阶段、突破真假与跟进、反转形态（楔形、三推、抛物线）、
    信号K线、缺口、止盈量度目标、早盘策略、ES 每日复盘。
  * 不确定处：本程序没有逐条观看全部视频并转录音频，
    以下规则是把上述公开标题/结构 + Al Brooks 通用框架，
    结合我自己的理解“翻译”成的可执行规则，不是 Louie 原话逐字复述。
    若某条规则与原视频细节有出入，以原视频为准。

本程序做什么：
  只做研究 + 历史回测。拉 Binance 公开 K 线（不需要 API Key，
  不下单、不接私钥、不花真钱），在 BTC/USDT 4 小时线上跑最近约 3 个月，
  输出总收益、最大回撤、胜率、交易次数、盈亏比等。

重要提醒（请先读）：
  * 任何策略都不能保证稳定盈利，回测赚钱不代表未来赚钱，
    回测亏钱也不代表方法全错——本程序的结论以实际跑出来的数字为准。
  * 本策略是“趋势回调 + 假突破反转”两套信号，只做 1% 风险、2R 止盈，
    优先控制回撤，不追求高收益。
  * 币市 7x24 小时，没有 ES 那种“早盘开盘”，所以 Louie 的早盘时间
    规则本程序不照搬，改用波动率过滤代替；做空只在可做空的账户
    （如合约）里才有意义，现货账户请把 ALLOW_SHORT 设为 False。

用法：
  python3 louie-pa-strategy.py
  python3 louie-pa-strategy.py --symbol ETHUSDT --interval 4h --days 92
  python3 louie-pa-strategy.py --csv 本地K线.csv   # 断网时用本地 CSV 复现
  python3 louie-pa-strategy.py --out-trades trades.csv --out-summary summary.json

只依赖：pandas / numpy / requests（均为常用库）。
"""

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

# ------------------------------------------------------------------
# 策略参数：全部集中在这里，改这里就能改策略，不用翻代码
# ------------------------------------------------------------------
SYMBOL = "BTCUSDT"        # 交易对：BTC/USDT（也可改 ETHUSDT）
INTERVAL = "4h"           # K 线周期：4 小时。3 个月约 550 根，比日线（约 90 根）样本多
DAYS = 92                 # 回测窗口：最近约 3 个月
INITIAL_EQUITY = 10000.0  # 初始资金，单位 USDT（模拟资金，不是真钱）
RISK_PCT = 0.01           # 每笔最多亏 1%（第 4 课 1% 规则）；假突破反转单只用一半，即 0.5%
RR_TARGET = 2.0           # 止盈 = 2R（2 倍风险），Louie 讲的“两倍盈亏比”起步价
ATR_PERIOD = 14           # ATR 周期
SWING_LEFT = 5            # 摆动高/低点：左侧要比前 5 根高/低
SWING_RIGHT = 3           # 右侧要等 3 根确认才算数（防事后诸葛亮，不用未来数据）
EMA_FAST = 20             # 快均线，只做趋势二次确认，不做主信号
EMA_SLOW = 50             # 慢均线
PULLBACK_MIN = 0.382      # 回调深度下限：回撤上一段涨幅的 38.2%
PULLBACK_MAX = 0.886      # 回调深度上限：回撤超过 88.6% 视为结构已坏，不做（深回调常见）
PULLBACK_MIN_BARS = 2     # 回调至少 2 根 K 线（太急的 1 根不算回调，是追涨）
PULLBACK_MAX_BARS = 20    # 回调超过 20 根 K 线，趋势可能已死，不做
PIN_WICK_RATIO = 2.0      # Pin Bar：下影线至少是实体的 2 倍
SWEEP_ATR = 0.3           # 假突破：扫出前高/前低至少 0.3 倍 ATR 才算“扫流动性”
STOP_BUFFER_ATR = 0.2     # 止损放在信号 K 线高/低点外，再加 0.2 倍 ATR 缓冲
STOP_MIN_ATR = 0.5        # 止损太近（<0.5 ATR）容易被扫，放弃
STOP_MAX_ATR = 2.5        # 止损太远（>2.5 ATR）盈亏比太差，放弃
MAX_HOLD_BARS = 24        # 最多持仓 24 根 4 小时线（4 天），到期没到止盈止损就平仓
MAX_POSITION_PCT = 0.5    # 单笔名义仓位不超过权益的 50%，防小止损算出过大仓位
MIN_ATR_PCT = 0.003       # ATR 小于价格的 0.3%：死水市场，不做
MAX_ATR_PCT = 0.05        # ATR 大于价格的 5%：极端波动，不做
COOLDOWN_BARS = 6         # 同一方向上一笔平仓后，至少隔 6 根 K 线再开新仓
FEE_RATE = 0.0004         # 手续费：每边 0.04%（按 Binance 吃单费率近似）
SLIPPAGE = 0.0002         # 滑点：每边 0.02%，入场/出场都往不利方向算
ALLOW_SHORT = True        # 允许做空。现货账户请改为 False，只做多
WARMUP_BARS = 60          # 前 60 根只算指标，不交易（均线/摆动需要预热）

# Binance 公开 K 线接口（不需要 Key）。api.binance.com 在本机被地域限制，
# 所以优先用 data-api.binance.vision（Binance 官方公开行情接口）。
BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]


# ------------------------------------------------------------------
# 1. 拉数据：只用公开接口，不带 Key，不下单
# ------------------------------------------------------------------
def fetch_klines(symbol, interval, days):
    """拉最近 days 天的已收盘 K 线，返回 DataFrame。失败则抛错，不编数据。"""
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - int(days * 24 * 3600 * 1000)
    params = {
        "symbol": symbol, "interval": interval,
        "startTime": start_ms, "endTime": end_ms, "limit": 1000,
    }
    last_err = None
    for base in BINANCE_ENDPOINTS:
        try:
            r = requests.get(base, params=params, timeout=20)
            r.raise_for_status()
            raw = r.json()
            if isinstance(raw, dict):  # 交易所返回了错误 JSON，不是 K 线数组
                raise ValueError(str(raw)[:200])
            if not raw:
                raise ValueError("接口返回空数据")
            break
        except Exception as e:  # noqa: BLE001 - 逐个接口重试，最后才报错
            last_err = e
            raw = None
    if raw is None:
        raise RuntimeError(f"拉取 {symbol} K 线失败，已试 {len(BINANCE_ENDPOINTS)} 个接口：{last_err}")

    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["close_time"] <= end_ms]  # 只留已收盘的 K 线，未收盘的当前根去掉
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "volume"]]


def load_csv(path):
    """本地 CSV 复现：列名 time,open,high,low,close,volume（time 可为 ISO 时间）。"""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"]).sort_values("time").reset_index(drop=True)


# ------------------------------------------------------------------
# 2. 指标：ATR、均线、摆动高低点（带右侧确认，不偷看未来）
# ------------------------------------------------------------------
def add_indicators(df):
    df = df.copy()
    # ATR：Wilder 平滑。先算真实波幅 TR，再做 14 期平滑。
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    # 摆动高/低点：某根 K 线的高点是前后共 9 根里的最高点才算。
    # 中心窗口会用到未来 3 根，所以整体右移 3 根：信号在确认那根才出现，
    # 回测里绝不用“当时还不知道”的摆动点。
    w = SWING_LEFT + SWING_RIGHT + 1
    roll_max = df["high"].rolling(w, center=True).max()
    roll_min = df["low"].rolling(w, center=True).min()
    df["swing_high"] = np.where(df["high"] == roll_max, df["high"], np.nan)
    df["swing_low"] = np.where(df["low"] == roll_min, df["low"], np.nan)
    df["swing_high"] = pd.Series(df["swing_high"]).shift(SWING_RIGHT)
    df["swing_low"] = pd.Series(df["swing_low"]).shift(SWING_RIGHT)
    return df


# ------------------------------------------------------------------
# 3. 信号 K 线：Pin Bar / 吞没 / 十字星——全部量化，不凭感觉
# ------------------------------------------------------------------
def bar_shape(o, h, l, c):
    """返回一根 K 线的实体、上下影线、振幅。"""
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    rng = h - l
    return body, upper, lower, rng


def is_pin_bull(o, h, l, c):
    """看涨 Pin Bar：长下影线、实体小、收在上半部、阳线。
    失效：下影线不够长、实体占振幅超 40%、收盘不是阳线，都不算。"""
    body, upper, lower, rng = bar_shape(o, h, l, c)
    if rng <= 0:
        return False
    return (c > o and lower >= PIN_WICK_RATIO * max(body, 1e-12)
            and lower >= 0.45 * rng and body <= 0.40 * rng)


def is_pin_bear(o, h, l, c):
    body, upper, lower, rng = bar_shape(o, h, l, c)
    if rng <= 0:
        return False
    return (c < o and upper >= PIN_WICK_RATIO * max(body, 1e-12)
            and upper >= 0.45 * rng and body <= 0.40 * rng)


def is_engulf_bull(o, h, l, c, po, pc):
    """看涨吞没：阳线实体完全包住前一根阴线实体，且比前实体大 20% 以上。
    失效：前一根不是阴线、包不住、实体没放大，都不算。"""
    body, _, _, _ = bar_shape(o, h, l, c)
    prev_body = abs(pc - po)
    return (c > o and pc < po and c >= po and o <= pc
            and body >= 1.2 * prev_body)


def is_engulf_bear(o, h, l, c, po, pc):
    body, _, _, _ = bar_shape(o, h, l, c)
    prev_body = abs(pc - po)
    return (c < o and pc > po and c <= po and o >= pc
            and body >= 1.2 * prev_body)


def is_doji_reject_bull(o, h, l, c):
    """十字星 + 长下影线：实体极小（<=10% 振幅），下影线占一半以上。
    这是弱信号，只在假突破反转里用，顺势回调里不用它。"""
    body, _, lower, rng = bar_shape(o, h, l, c)
    return rng > 0 and body <= 0.10 * rng and lower >= 0.5 * rng and c > o


def is_doji_reject_bear(o, h, l, c):
    body, upper, _, rng = bar_shape(o, h, l, c)
    return rng > 0 and body <= 0.10 * rng and upper >= 0.5 * rng and c < o


def signal_type(i, df, direction):
    """判断第 i 根 K 线是不是该方向的信号 K 线。返回名字或 None。"""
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


# ------------------------------------------------------------------
# 4. 回测主循环：一次只持一仓，信号在收盘确认，下一根开盘进场
#    v1.1 改动（针对初版漏斗诊断）：回调按“整段趋势腿”算，不再只取
#    最近两个摆动点——后者方向来回翻，是初版 3 个月只出 1 个顺势信号
#    的主因；假突破反转单风险减半（逆势单不能和顺势单同等下注）。
# ------------------------------------------------------------------
def backtest(df, initial_equity=INITIAL_EQUITY, risk_pct=RISK_PCT,
             rr_target=RR_TARGET, allow_short=ALLOW_SHORT):
    """权益法记账，全程只用一个 equity 变量，绝不现金+持仓双重记账。
    开仓时 equity 不动，只记 entry_equity；持仓时 equity = 入场权益 + 浮盈 - 已付手续费；
    平仓时 equity = 入场权益 + 实现盈亏。"""
    df = add_indicators(df)
    n = len(df)
    equity = float(initial_equity)
    position = 0          # 0 空仓，1 做多，-1 做空
    pos_size = 0.0
    entry_price = 0.0
    stop_price = 0.0
    tp_price = 0.0
    entry_bar = -1
    entry_equity = float(initial_equity)
    entry_fee = 0.0
    last_exit_bar = -10 ** 9
    trades = []
    equity_curve = []
    swings = []           # 已确认的摆动点（时间顺序）：(bar序号, 价格, "high"/"low")
    seen_high, seen_low = set(), set()
    prev_trend = 0        # 上一根的趋势方向，用于发现趋势翻转
    leg_low = leg_high = None   # 当前趋势腿的低点/高点（整段趋势腿，不是最近两个摆动点）
    leg_low_bar = leg_high_bar = -1

    def close_trade(i, exit_price_raw, exit_reason):
        """平仓结算：返回实现盈亏，并把 trade 记录补全。"""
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
            "r_multiple": round(float(pnl / t["risk_amount"]), 3) if t["risk_amount"] > 0 else None,
        })
        position, pos_size = 0, 0.0
        return pnl

    for i in range(n):
        row = df.iloc[i]
        # 记录新确认的摆动点（只记第一次出现的位置，避免重复）
        if not pd.isna(row["swing_high"]) and i not in seen_high:
            seen_high.add(i)
            swings.append((i, float(row["swing_high"]), "high"))
        if not pd.isna(row["swing_low"]) and i not in seen_low:
            seen_low.add(i)
            swings.append((i, float(row["swing_low"]), "low"))

        # ---- 持仓管理：止损 / 止盈 / 到期，先处理再找新信号 ----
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
            # 未平：按收盘价盯市记权益曲线（含浮盈亏）
            mark = entry_equity + position * pos_size * (float(row["close"]) - entry_price) - entry_fee
            equity_curve.append(float(mark))
            continue

        # 空仓：权益就是上次结算后的权益
        equity_curve.append(float(equity))

        # ---- 找新信号：预热期、冷却期、波动率过滤 ----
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

        # ---- 趋势：最近两组摆动高/低点是否创新高/新低 ----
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
        ema_trend = 1 if float(row["ema_fast"]) > float(row["ema_slow"]) else -1

        # 当前趋势腿（整段）：趋势翻转时，从该趋势起点的摆动点重新量腿；
        # 趋势延续时，腿的高/低点随新确认的摆动点不断外推。
        # 这才是 Louie 说的“回调”——回撤整段趋势腿，不是回撤最近两个摆动点。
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

        o, h, l, c = (float(row[x]) for x in ["open", "high", "low", "close"])
        setup, direction = None, 0

        # ---- 信号 A：顺势回调（主信号）----
        if leg is not None and trend != 0 and trend == leg[4]:
            leg_low, leg_high, low_bar, high_bar, _ = leg
            leg_size = leg_high - leg_low
            if leg_size > atr:  # 波段太小不算数，至少 1 倍 ATR
                if trend == 1:
                    retrace = (leg_high - c) / leg_size
                    pullback_bars = i - high_bar
                else:
                    retrace = (c - leg_low) / leg_size
                    pullback_bars = i - low_bar
                if (PULLBACK_MIN <= retrace <= PULLBACK_MAX
                        and PULLBACK_MIN_BARS <= pullback_bars <= PULLBACK_MAX_BARS
                        and trend == ema_trend):
                    sig = signal_type(i, df, trend)
                    if sig:
                        setup, direction = f"顺势回调+{sig}", trend

        # ---- 信号 B：假突破反转（副信号，更严格）----
        if setup is None:
            if trend == -1 or trend == 0:
                prev_low = lows[-1][1]
                if l < prev_low - SWEEP_ATR * atr and c > prev_low:
                    bearish = int(sum(1 for k in range(1, 3)
                                      if df.iloc[i - k]["close"] < df.iloc[i - k]["open"]))
                    sig = signal_type(i, df, 1)
                    if sig is None and is_doji_reject_bull(o, h, l, c):
                        sig = "十字星拒绝"
                    if sig and bearish >= 1:
                        setup, direction = f"假突破反转+{sig}", 1
            if setup is None and allow_short and (trend == 1 or trend == 0):
                prev_high = highs[-1][1]
                if h > prev_high + SWEEP_ATR * atr and c < prev_high:
                    bullish = int(sum(1 for k in range(1, 3)
                                      if df.iloc[i - k]["close"] > df.iloc[i - k]["open"]))
                    sig = signal_type(i, df, -1)
                    if sig is None and is_doji_reject_bear(o, h, l, c):
                        sig = "十字星拒绝"
                    if sig and bullish >= 1:
                        setup, direction = f"假突破反转+{sig}", -1

        if setup is None or direction == 0:
            continue
        if direction == -1 and not allow_short:
            continue

        # ---- 入场与止损：下一根开盘进，止损=信号 K 线外 + 缓冲 ----
        entry = float(df.iloc[i + 1]["open"])
        if direction == 1:
            stop = l - STOP_BUFFER_ATR * atr
        else:
            stop = h + STOP_BUFFER_ATR * atr
        risk = abs(entry - stop)
        if risk < STOP_MIN_ATR * atr or risk > STOP_MAX_ATR * atr:
            continue  # 止损太近会被扫、太远盈亏比差，放弃这笔

        # ---- 仓位：1% 风险规则，名义仓位封顶 50% 权益 ----
        # 逆势的假突破反转单风险减半（0.5%）：顺势和逆势不能同等下注。
        risk_pct_eff = risk_pct * 0.5 if setup.startswith("假突破") else risk_pct
        risk_amount = equity * risk_pct_eff
        size = risk_amount / risk
        max_size = (equity * MAX_POSITION_PCT) / entry
        if size > max_size:
            size = max_size
        if size <= 0:
            continue
        # 封顶后实际承担的风险会小于计划值（4 小时线止损常在 1%~2% 价位，
        # 1% 风险对应的名义仓位常超 50% 权益）：R 倍数必须按实际风险算，
        # 否则赢单的 R 会被低估、亏单的 R 会被高估。
        risk_amount = size * risk
        entry_adj = entry * (1 + SLIPPAGE) if direction == 1 else entry * (1 - SLIPPAGE)
        if direction == 1:
            tp = entry_adj + rr_target * risk
        else:
            tp = entry_adj - rr_target * risk

        position = direction
        pos_size = float(size)
        entry_price = float(entry_adj)
        stop_price = float(stop)
        tp_price = float(tp)
        entry_bar = i + 1  # 实际进场在下一根，持仓从那根开始算
        entry_equity = float(equity)
        entry_fee = float(size * entry_adj * FEE_RATE)
        trades.append({
            "setup": setup, "direction": "做多" if direction == 1 else "做空",
            "signal_time": str(row["time"]), "signal_close": round(c, 2),
            "entry_time": str(df.iloc[i + 1]["time"]), "entry_price": round(float(entry_adj), 2),
            "stop_price": round(float(stop), 2), "tp_price": round(float(tp), 2),
            "risk_per_unit": round(float(risk), 2), "size": round(float(size), 6),
            "risk_amount": round(float(risk_amount), 2),
            "atr": round(float(atr), 2), "trend": int(trend),
            "exit_time": None, "exit_price": None, "exit_reason": "持仓中",
            "hold_bars": None, "pnl": None, "r_multiple": None,
        })

    # ---- 收尾：仍持仓的按最后一根收盘价平仓（只为统计，不算新信号）----
    if position != 0 and trades:
        close_trade(n - 1, float(df.iloc[-1]["close"]), "回测结束平仓")
        equity_curve[-1] = float(equity)

    # ---- 统计：只用已平仓的交易算胜率/盈亏比 ----
    closed = [t for t in trades if t["pnl"] is not None]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    total_pnl = sum(t["pnl"] for t in closed)
    final_equity = initial_equity + total_pnl
    total_return = total_pnl / initial_equity
    # 最大回撤：按每根 K 线的盯市权益曲线算（含持仓浮亏）
    eq_curve = np.array(equity_curve, dtype=float)
    peak = np.maximum.accumulate(eq_curve)
    dd = (eq_curve - peak) / peak
    max_dd_pct = abs(float(dd.min())) if len(dd) else 0.0
    win_rate = len(wins) / len(closed) if closed else 0.0
    avg_win = float(np.mean([t["pnl"] for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t["pnl"] for t in losses])) if losses else 0.0
    profit_factor = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) \
        if losses and sum(t["pnl"] for t in losses) != 0 else float("inf") if wins else 0.0
    avg_r = float(np.mean([t["r_multiple"] for t in closed])) if closed else 0.0
    max_losing_streak, cur = 0, 0
    for t in closed:
        cur = cur + 1 if t["pnl"] <= 0 else 0
        max_losing_streak = max(max_losing_streak, cur)

    summary = {
        "symbol": SYMBOL, "interval": INTERVAL,
        "data_start": str(df.iloc[0]["time"]),
        "data_end": str(df.iloc[-1]["time"]),
        "bars": int(n),
        "trade_start": str(df.iloc[WARMUP_BARS]["time"]),
        "initial_equity": initial_equity,
        "final_equity": round(float(final_equity), 2),
        "total_pnl": round(float(total_pnl), 2),
        "total_return_pct": round(float(total_return * 100), 2),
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
    }
    return summary, trades, df, equity_curve


# ------------------------------------------------------------------
# 5. 主程序：拉数据 → 回测 → 打印结果（数字全部来自这次运行，不编造）
# ------------------------------------------------------------------
def main():
    global SYMBOL, INTERVAL
    ap = argparse.ArgumentParser(description="Louie 价格行为策略回测（历史回测，非实盘）")
    ap.add_argument("--symbol", default=SYMBOL)
    ap.add_argument("--interval", default=INTERVAL)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--initial", type=float, default=INITIAL_EQUITY)
    ap.add_argument("--risk", type=float, default=RISK_PCT)
    ap.add_argument("--rr", type=float, default=RR_TARGET)
    ap.add_argument("--no-short", action="store_true", help="只做多，不做空（现货账户用）")
    ap.add_argument("--csv", default=None, help="本地 K 线 CSV（time,open,high,low,close,volume）")
    ap.add_argument("--out-trades", default=None)
    ap.add_argument("--out-summary", default=None)
    args = ap.parse_args()

    SYMBOL, INTERVAL = args.symbol, args.interval

    if args.csv:
        df = load_csv(args.csv)
        print(f"使用本地 CSV：{args.csv}，共 {len(df)} 根 K 线")
    else:
        print(f"正在拉取 {args.symbol} {args.interval} 公开 K 线（最近 {args.days} 天）…")
        df = fetch_klines(args.symbol, args.interval, args.days)
        print(f"拉到 {len(df)} 根已收盘 K 线：{df.iloc[0]['time']} ~ {df.iloc[-1]['time']}")

    summary, trades, _, _ = backtest(
        df, initial_equity=args.initial, risk_pct=args.risk,
        rr_target=args.rr, allow_short=not args.no_short)

    print("\n========== 回测结果（历史回测，不是实盘，不保证未来盈利）==========")
    print(f"品种 / 周期     ：{summary['symbol']} / {summary['interval']}")
    print(f"数据区间        ：{summary['data_start']} ~ {summary['data_end']}（{summary['bars']} 根）")
    print(f"可交易起点     ：{summary['trade_start']}（前 {WARMUP_BARS} 根预热）")
    print(f"初始资金        ：{summary['initial_equity']:.2f} USDT")
    print(f"最终权益        ：{summary['final_equity']:.2f} USDT")
    print(f"总盈亏          ：{summary['total_pnl']:.2f} USDT（{summary['total_return_pct']:.2f}%）")
    print(f"最大回撤        ：{summary['max_drawdown_pct']:.2f}%（按每根 K 线盯市权益算）")
    print(f"交易次数        ：{summary['trades']}（胜 {summary['wins']} / 负 {summary['losses']}）")
    print(f"胜率            ：{summary['win_rate_pct']:.2f}%")
    print(f"平均盈利 / 亏损 ：{summary['avg_win']:.2f} / {summary['avg_loss']:.2f} USDT")
    print(f"盈亏比（总盈利/总亏损）：{summary['profit_factor']}")
    print(f"平均每笔 R      ：{summary['avg_r']} R（1R = 1% 风险额）")
    print(f"每笔期望        ：{summary['expectancy_per_trade']:.2f} USDT")
    print(f"最长连亏        ：{summary['max_losing_streak']} 笔")
    print("==================================================================")
    for t in trades:
        print(f"{t['signal_time'][:16]} {t['direction']}{t['setup']} "
              f"入 {t['entry_price']} 止 {t['stop_price']} 盈 {t['tp_price']} "
              f"出 {t['exit_price']}（{t['exit_reason']}） pnl {t['pnl']} USDT（{t['r_multiple']}R）")

    if args.out_trades:
        pd.DataFrame(trades).to_csv(args.out_trades, index=False)
        print(f"\n交易明细已保存：{args.out_trades}")
    if args.out_summary:
        with open(args.out_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"回测摘要已保存：{args.out_summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
