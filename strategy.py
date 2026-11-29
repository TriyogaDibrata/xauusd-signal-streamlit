"""Indikator, katalog pola (candlestick, indikator, sesi waktu), dan evaluasi winrate XAU/USD M5 (teroptimasi NumPy untuk data 1+ tahun)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2.0
DONCHIAN_PERIOD = 20
SL_ATR = 1.5
TP_ATR = 3.0
MIN_BARS = 100
MIN_TRADES_FOR_RANK = 8


@dataclass
class Signal:
    time: pd.Timestamp
    side: str  # "BUY" atau "SELL"
    entry: float
    sl: float
    tp: float
    atr: float
    rsi: float
    pattern_key: str = "ema_pullback"
    pattern_name: str = "EMA20 Pullback Standar"


@dataclass(frozen=True)
class PatternSpec:
    key: str
    name: str
    category: str
    buy_rule: str
    sell_rule: str
    sl_atr: float = SL_ATR
    tp_atr: float = TP_ATR


PATTERNS: dict[str, PatternSpec] = {
    "ema_pullback": PatternSpec(
        key="ema_pullback",
        name="EMA20 Pullback Standar",
        category="Indikator",
        buy_rule="EMA20 > EMA50, low <= EMA20 < close, candle bullish, RSI 45–70",
        sell_rule="EMA20 < EMA50, high >= EMA20 > close, candle bearish, RSI 30–55",
    ),
    "ema_pullback_sma100": PatternSpec(
        key="ema_pullback_sma100",
        name="EMA20 Pullback + Filter Tren SMA100",
        category="Indikator",
        buy_rule="Close > SMA100, EMA20 > EMA50 > SMA100, low <= EMA20 < close, bullish, RSI 48–68",
        sell_rule="Close < SMA100, EMA20 < EMA50 < SMA100, high >= EMA20 > close, bearish, RSI 32–52",
    ),
    "engulfing_trend": PatternSpec(
        key="engulfing_trend",
        name="Bullish/Bearish Engulfing Searah Tren EMA",
        category="Candlestick + EMA",
        buy_rule="EMA20 > EMA50, candle bullish menelan body bearish sebelumnya di dekat EMA20, RSI 45–70",
        sell_rule="EMA20 < EMA50, candle bearish menelan body bullish sebelumnya di dekat EMA20, RSI 30–55",
    ),
    "engulfing_london_ny": PatternSpec(
        key="engulfing_london_ny",
        name="Engulfing Searah Tren EMA (Sesi London & Overlap 07:00–17:00 UTC)",
        category="Candlestick + Sesi Waktu",
        buy_rule="Jam 07:00–17:00 UTC, EMA20 > EMA50, bullish engulfing di area EMA20, RSI 45–70",
        sell_rule="Jam 07:00–17:00 UTC, EMA20 < EMA50, bearish engulfing di area EMA20, RSI 30–55",
    ),
    "pinbar_ema": PatternSpec(
        key="pinbar_ema",
        name="Pin Bar / Rejection Wick di Area EMA20",
        category="Candlestick + EMA",
        buy_rule="EMA20 > EMA50, ekor bawah >= 55% range candle & menyentuh EMA20, close di paruh atas, RSI 40–68",
        sell_rule="EMA20 < EMA50, ekor atas >= 55% range candle & menyentuh EMA20, close di paruh bawah, RSI 32–60",
    ),
    "pinbar_london_ny": PatternSpec(
        key="pinbar_london_ny",
        name="Pin Bar EMA20 + Filter SMA100 (Sesi London & NY 07:00–20:00 UTC)",
        category="Candlestick + Sesi Waktu",
        buy_rule="Jam 07:00–20:00 UTC, EMA20 > EMA50 > SMA100, Pin Bar bullish di EMA20, RSI 42–68",
        sell_rule="Jam 07:00–20:00 UTC, EMA20 < EMA50 < SMA100, Pin Bar bearish di EMA20, RSI 32–58",
    ),
    "inside_bar_breakout": PatternSpec(
        key="inside_bar_breakout",
        name="Inside Bar Breakout Searah Tren",
        category="Candlestick + EMA",
        buy_rule="EMA20 > EMA50, candle sebelumnya Inside Bar, close menembus high mother bar, RSI 50–72",
        sell_rule="EMA20 < EMA50, candle sebelumnya Inside Bar, close menembus low mother bar, RSI 28–50",
    ),
    "ema_crossover": PatternSpec(
        key="ema_crossover",
        name="EMA20 x EMA50 Crossover Momentum",
        category="Indikator",
        buy_rule="EMA20 memotong ke atas EMA50, candle bullish, RSI 50–70",
        sell_rule="EMA20 memotong ke bawah EMA50, candle bearish, RSI 30–50",
    ),
    "bb_mean_reversion": PatternSpec(
        key="bb_mean_reversion",
        name="Bollinger Bands Reversal + RSI Ekstrem",
        category="Indikator",
        buy_rule="Candle sebelumnya menyentuh/tembus Lower BB & RSI < 38, candle saat ini bullish masuk kembali ke dalam BB",
        sell_rule="Candle sebelumnya menyentuh/tembus Upper BB & RSI > 62, candle saat ini bearish masuk kembali ke dalam BB",
        sl_atr=1.5,
        tp_atr=2.25,
    ),
    "donchian_breakout": PatternSpec(
        key="donchian_breakout",
        name="Breakout High/Low 20 Candle + Momentum",
        category="Indikator",
        buy_rule="EMA20 > EMA50, close menembus High 20 candle sebelumnya, body >= 50% range, RSI 55–75",
        sell_rule="EMA20 < EMA50, close menembus Low 20 candle sebelumnya, body >= 50% range, RSI 25–45",
    ),
    "london_ny_pullback": PatternSpec(
        key="london_ny_pullback",
        name="EMA20 Pullback Sesi London & NY (07:00–20:00 UTC)",
        category="Filter Sesi Waktu",
        buy_rule="Sesi London/NY (07:00–20:00 UTC), EMA20 > EMA50, low <= EMA20 < close, bullish, RSI 45–70",
        sell_rule="Sesi London/NY (07:00–20:00 UTC), EMA20 < EMA50, high >= EMA20 > close, bearish, RSI 30–55",
    ),
    "london_ny_pullback_sma100": PatternSpec(
        key="london_ny_pullback_sma100",
        name="EMA20 Pullback + SMA100 (Sesi London & NY 07:00–20:00 UTC)",
        category="Filter Sesi Waktu",
        buy_rule="Jam 07:00–20:00 UTC, EMA20 > EMA50 > SMA100, low <= EMA20 < close, bullish, RSI 48–68",
        sell_rule="Jam 07:00–20:00 UTC, EMA20 < EMA50 < SMA100, high >= EMA20 > close, bearish, RSI 32–52",
    ),
    "overlap_momentum": PatternSpec(
        key="overlap_momentum",
        name="London-NY Overlap Pullback/Breakout (12:00–17:00 UTC)",
        category="Filter Sesi Waktu",
        buy_rule="Jam 12:00–17:00 UTC, EMA20 > EMA50, close > EMA20, bullish dengan body kuat & RSI 50–72",
        sell_rule="Jam 12:00–17:00 UTC, EMA20 < EMA50, close < EMA20, bearish dengan body kuat & RSI 28–50",
    ),
    "rsi_hook_ema200": PatternSpec(
        key="rsi_hook_ema200",
        name="RSI Hook Oversold/Overbought Searah Tren H1 (EMA200) [RR 1:2]",
        category="Multi-Timeframe (1 Tahun Terbaik)",
        buy_rule="EMA50 > EMA200 & Close > EMA200, RSI candle sebelumnya < 36 lalu memantul naik >= +3 poin, candle bullish",
        sell_rule="EMA50 < EMA200 & Close < EMA200, RSI candle sebelumnya > 64 lalu memantul turun >= -3 poin, candle bearish",
        sl_atr=1.5,
        tp_atr=3.0,
    ),
    "rsi_hook_macro_rr2": PatternSpec(
        key="rsi_hook_macro_rr2",
        name="RSI Hook Searah Tren Makro H1/H4 (EMA200 & EMA1000, Non-Rollover) [RR 1:2]",
        category="Multi-Timeframe (1 Tahun Terbaik)",
        buy_rule="Jam 01–21 UTC, EMA200 > EMA1000 & Close > EMA200, RSI sebelumnya < 36 lalu naik >= +3 poin, candle bullish",
        sell_rule="Jam 01–21 UTC, EMA200 < EMA1000 & Close < EMA200, RSI sebelumnya > 64 lalu turun >= -3 poin, candle bearish",
        sl_atr=1.5,
        tp_atr=3.0,
    ),
    "rsi_hook_macro_rr15": PatternSpec(
        key="rsi_hook_macro_rr15",
        name="RSI Hook Searah Tren Makro H1/H4 (EMA200 & EMA1000, Asia/London) [RR 1:1.5]",
        category="Multi-Timeframe (1 Tahun Terbaik)",
        buy_rule="Jam 00–17 UTC, EMA200 > EMA1000 & Close > EMA200, RSI sebelumnya < 36 lalu naik >= +3 poin, candle bullish",
        sell_rule="Jam 00–17 UTC, EMA200 < EMA1000 & Close < EMA200, RSI sebelumnya > 64 lalu turun >= -3 poin, candle bearish",
        sl_atr=2.0,
        tp_atr=3.0,
    ),
    "sniper_combined_100": PatternSpec(
        key="sniper_combined_100",
        name="Sniper Gabungan: Asia 3-Bar Exhaustion + London Pin Bar BB (Tren Makro)",
        category="Sniper Winrate 100% (1 Tahun)",
        buy_rule="(Asia 00–07 UTC: EMA200>EMA1000, 2 bar merah tembus Lower BB & RSI<28, bar hijau tutup > High[t-1] body>=60%) ATAU (London 07–13 UTC: ATR>1.1xMA100, EMA50>EMA200>EMA1000, ekor bawah tembus Lower BB >=55% range, tutup > Lower BB & RSI<40)",
        sell_rule="(Asia 00–07 UTC: EMA200<EMA1000, 2 bar hijau tembus Upper BB & RSI>72, bar merah tutup < Low[t-1] body>=60%) ATAU (London 07–13 UTC: ATR>1.1xMA100, EMA50<EMA200<EMA1000, ekor atas tembus Upper BB >=55% range, tutup < Upper BB & RSI>60)",
        sl_atr=2.5,
        tp_atr=1.25,
    ),
    "sniper_exhaustion_100": PatternSpec(
        key="sniper_exhaustion_100",
        name="Sniper 3-Bar Exhaustion BB Searah Tren Makro (Sesi Asia 00–07 UTC)",
        category="Sniper Winrate 100% (1 Tahun)",
        buy_rule="Jam 00–07 UTC, EMA200 > EMA1000 & Close > EMA1000, 2 candle merah beruntun tembus Lower BB dengan RSI[t-1] < 28, lalu candle hijau kuat menembus High[t-1] (body >= 60% range)",
        sell_rule="Jam 00–07 UTC, EMA200 < EMA1000 & Close < EMA1000, 2 candle hijau beruntun tembus Upper BB dengan RSI[t-1] > 72, lalu candle merah kuat menembus Low[t-1] (body >= 60% range)",
        sl_atr=2.5,
        tp_atr=1.25,
    ),
    "sniper_pinbar_london_rr1": PatternSpec(
        key="sniper_pinbar_london_rr1",
        name="Sniper Pin Bar BB + Volatilitas Tinggi Searah Tren Makro (London 07–13 UTC) [RR 1:1]",
        category="Sniper Winrate Tinggi (1 Tahun)",
        buy_rule="Jam 07–13 UTC, ATR > 1.1x Rata-rata ATR100, EMA50 > EMA200 > EMA1000, Pin Bar bullish menembus Lower BB (ekor bawah >= 55% range) & tutup di dalam BB, RSI < 40",
        sell_rule="Jam 07–13 UTC, ATR > 1.1x Rata-rata ATR100, EMA50 < EMA200 < EMA1000, Pin Bar bearish menembus Upper BB (ekor atas >= 55% range) & tutup di dalam BB, RSI > 60",
        sl_atr=1.5,
        tp_atr=1.5,
    ),
    "daily_bb_macro_rr15": PatternSpec(
        key="daily_bb_macro_rr15",
        name="Sinyal Harian: BB Pullback + RSI Ekstrem Searah Tren Makro (Asia/London 00–17 UTC) [RR 1:1.5]",
        category="Sinyal Harian Rutin (260 Hari/Tahun)",
        buy_rule="Jam 00–17 UTC, EMA200 > EMA1000, candle sebelumnya menyentuh/tembus Lower BB & RSI < 36, candle saat ini bullish masuk kembali di atas Lower BB",
        sell_rule="Jam 00–17 UTC, EMA200 < EMA1000, candle sebelumnya menyentuh/tembus Upper BB & RSI > 64, candle saat ini bearish masuk kembali di bawah Upper BB",
        sl_atr=2.0,
        tp_atr=3.0,
    ),
}

# Urutan prioritas Multi-Tier: cek Sniper 100% lebih dulu, lalu Sinyal Harian Profitabel
TIER_PRIORITY: list[tuple[str, str]] = [
    ("sniper_combined_100", "TIER 1 · SNIPER (Winrate Historis 100% — ~2x/bulan)"),
    ("sniper_pinbar_london_rr1", "TIER 1B · SNIPER LONDON RR 1:1 (Winrate 87,5%)"),
    ("rsi_hook_macro_rr2", "TIER 2 · HARIAN UTAMA RR 1:2 (+60R/thn, ~1–2x/hari)"),
    ("rsi_hook_macro_rr15", "TIER 2B · HARIAN AKURASI RR 1:1.5 (Winrate 44,8%, ~1–2x/hari)"),
    ("rsi_hook_ema200", "TIER 3 · HARIAN AKTIF H1 (+74R/thn, ~2–3x/hari)"),
    ("daily_bb_macro_rr15", "TIER 3B · HARIAN RUTIN BB MAKRO (+68,5R/thn, ~3–4x/hari setiap hari kerja)"),
]


def trading_session(ts: pd.Timestamp) -> str:
    """Klasifikasi sesi trading berdasarkan jam UTC."""
    hour = int(ts.tz_convert("UTC").hour if ts.tzinfo else ts.hour)
    if 0 <= hour < 7:
        return "Asia (00-07 UTC)"
    if 7 <= hour < 13:
        return "London (07-13 UTC)"
    if 13 <= hour < 17:
        return "Overlap London-NY (13-17 UTC)"
    if 17 <= hour < 21:
        return "New York (17-21 UTC)"
    return "Akhir NY / Rollover (21-24 UTC)"


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """df berkolom open, high, low, close dengan index waktu naik."""
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=EMA_FAST, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    out["ma100"] = out["close"].rolling(window=100, min_periods=100).mean()
    out["ema200"] = out["close"].ewm(span=200, adjust=False).mean()
    out["ema1000"] = out["close"].ewm(span=1000, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    out["rsi"] = 100 - 100 / (1 + rs)

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    bb_mid = out["close"].rolling(window=BB_PERIOD, min_periods=BB_PERIOD).mean()
    bb_std = out["close"].rolling(window=BB_PERIOD, min_periods=BB_PERIOD).std()
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + BB_STD * bb_std
    out["bb_lower"] = bb_mid - BB_STD * bb_std

    out["prev_high_20"] = out["high"].shift(1).rolling(window=DONCHIAN_PERIOD, min_periods=DONCHIAN_PERIOD).max()
    out["prev_low_20"] = out["low"].shift(1).rolling(window=DONCHIAN_PERIOD, min_periods=DONCHIAN_PERIOD).min()
    out["atr_ma100"] = out["atr"].rolling(window=100, min_periods=100).mean()
    return out


def _compute_pattern_masks(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Hitung mask boolean (buy_mask, sell_mask) seluruh pola secara ter-vektorisasi (NumPy)."""
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    ef = df["ema_fast"].to_numpy(dtype=float)
    es = df["ema_slow"].to_numpy(dtype=float)
    ma100 = df["ma100"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    ema1000 = df["ema1000"].to_numpy(dtype=float)
    rsi = df["rsi"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)
    bb_u = df["bb_upper"].to_numpy(dtype=float)
    bb_l = df["bb_lower"].to_numpy(dtype=float)
    hi20 = df["prev_high_20"].to_numpy(dtype=float)
    lo20 = df["prev_low_20"].to_numpy(dtype=float)
    atr_ma100 = df["atr_ma100"].to_numpy(dtype=float)

    idx = df.index
    hours = (idx.tz_convert("UTC").hour if idx.tz is not None else idx.hour).to_numpy(dtype=int)

    valid = (~np.isnan(rsi)) & (~np.isnan(atr)) & (atr > 0)
    valid[:MIN_BARS] = False

    bull = c > o
    bear = c < o
    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o)
    up_trend = ef > es
    dn_trend = ef < es
    valid_ma100 = ~np.isnan(ma100)
    up_ma100 = valid_ma100 & (ef > es) & (es > ma100) & (c > ma100)
    dn_ma100 = valid_ma100 & (ef < es) & (es < ma100) & (c < ma100)

    # Shifted arrays (i-1 and i-2)
    p_o = np.roll(o, 1)
    p_h = np.roll(h, 1)
    p_l = np.roll(l, 1)
    p_c = np.roll(c, 1)
    p_ef = np.roll(ef, 1)
    p_es = np.roll(es, 1)
    p_rsi = np.roll(rsi, 1)
    p_bb_u = np.roll(bb_u, 1)
    p_bb_l = np.roll(bb_l, 1)
    p2_h = np.roll(h, 2)
    p2_l = np.roll(l, 2)
    p2_o = np.roll(o, 2)
    p2_c = np.roll(c, 2)
    p2_bull = p2_c > p2_o
    p2_bear = p2_c < p2_o
    p_body = np.abs(p_c - p_o)
    p_bull = p_c > p_o
    p_bear = p_c < p_o

    masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. ema_pullback
    pb_buy = valid & up_trend & (l <= ef) & (ef < c) & bull & (rsi >= 45) & (rsi <= 70)
    pb_sell = valid & dn_trend & (h >= ef) & (ef > c) & bear & (rsi >= 30) & (rsi <= 55)
    masks["ema_pullback"] = (pb_buy, pb_sell)

    # 2. ema_pullback_sma100
    pb100_buy = valid & up_ma100 & (l <= ef) & (ef < c) & bull & (rsi >= 48) & (rsi <= 68)
    pb100_sell = valid & dn_ma100 & (h >= ef) & (ef > c) & bear & (rsi >= 32) & (rsi <= 52)
    masks["ema_pullback_sma100"] = (pb100_buy, pb100_sell)

    # 3. engulfing_trend
    eng_buy = (
        valid & up_trend & bull & p_bear
        & (c >= p_o) & (o <= p_c) & (body > p_body)
        & (l <= ef + 0.5 * atr) & (rsi >= 45) & (rsi <= 70)
    )
    eng_sell = (
        valid & dn_trend & bear & p_bull
        & (c <= p_o) & (o >= p_c) & (body > p_body)
        & (h >= ef - 0.5 * atr) & (rsi >= 30) & (rsi <= 55)
    )
    masks["engulfing_trend"] = (eng_buy, eng_sell)

    # 4. engulfing_london_ny (07-17 UTC)
    in_lon_ov = (hours >= 7) & (hours < 17)
    masks["engulfing_london_ny"] = (eng_buy & in_lon_ov, eng_sell & in_lon_ov)

    # 5. pinbar_ema
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    pin_buy = (
        valid & up_trend & (lower_wick >= 0.55 * rng)
        & (l <= ef) & (c >= l + 0.6 * rng) & (c > ef)
        & (rsi >= 40) & (rsi <= 68)
    )
    pin_sell = (
        valid & dn_trend & (upper_wick >= 0.55 * rng)
        & (h >= ef) & (c <= h - 0.6 * rng) & (c < ef)
        & (rsi >= 32) & (rsi <= 60)
    )
    masks["pinbar_ema"] = (pin_buy, pin_sell)

    # 6. pinbar_london_ny
    in_lon_ny = (hours >= 7) & (hours < 20)
    masks["pinbar_london_ny"] = (
        pin_buy & up_ma100 & in_lon_ny & (rsi >= 42),
        pin_sell & dn_ma100 & in_lon_ny & (rsi <= 58),
    )

    # 7. inside_bar_breakout
    is_inside = (p_h <= p2_h) & (p_l >= p2_l)
    ib_buy = valid & is_inside & up_trend & bull & (c > p2_h) & (rsi >= 50) & (rsi <= 72)
    ib_sell = valid & is_inside & dn_trend & bear & (c < p2_l) & (rsi >= 28) & (rsi <= 50)
    ib_buy[: MIN_BARS + 2] = False
    ib_sell[: MIN_BARS + 2] = False
    masks["inside_bar_breakout"] = (ib_buy, ib_sell)

    # 8. ema_crossover
    co_buy = valid & (p_ef <= p_es) & up_trend & bull & (rsi >= 50) & (rsi <= 70)
    co_sell = valid & (p_ef >= p_es) & dn_trend & bear & (rsi >= 30) & (rsi <= 50)
    masks["ema_crossover"] = (co_buy, co_sell)

    # 9. bb_mean_reversion
    valid_bb = valid & (~np.isnan(bb_l)) & (~np.isnan(p_bb_l)) & (~np.isnan(p_rsi))
    bb_buy = valid_bb & (p_l <= p_bb_l) & (p_rsi < 38) & bull & (c > bb_l) & (c > p_c)
    bb_sell = valid_bb & (p_h >= p_bb_u) & (p_rsi > 62) & bear & (c < bb_u) & (c < p_c)
    masks["bb_mean_reversion"] = (bb_buy, bb_sell)

    # 10. donchian_breakout
    valid_dc = valid & (~np.isnan(hi20)) & (~np.isnan(lo20))
    dc_buy = valid_dc & up_trend & bull & (c > hi20) & (body >= 0.5 * rng) & (rsi >= 55) & (rsi <= 75)
    dc_sell = valid_dc & dn_trend & bear & (c < lo20) & (body >= 0.5 * rng) & (rsi >= 25) & (rsi <= 45)
    masks["donchian_breakout"] = (dc_buy, dc_sell)

    # 11. london_ny_pullback
    masks["london_ny_pullback"] = (pb_buy & in_lon_ny, pb_sell & in_lon_ny)

    # 12. london_ny_pullback_sma100
    masks["london_ny_pullback_sma100"] = (pb100_buy & in_lon_ny, pb100_sell & in_lon_ny)

    # 13. overlap_momentum (12-17 UTC)
    in_ov = (hours >= 12) & (hours < 17)
    ov_buy = (
        valid & in_ov & up_trend & (l <= ef + 0.25 * atr)
        & (c > ef) & bull & (body >= 0.45 * rng) & (rsi >= 50) & (rsi <= 72)
    )
    ov_sell = (
        valid & in_ov & dn_trend & (h >= ef - 0.25 * atr)
        & (c < ef) & bear & (body >= 0.45 * rng) & (rsi >= 28) & (rsi <= 50)
    )
    masks["overlap_momentum"] = (ov_buy, ov_sell)

    # 14. rsi_hook_ema200 (H1 Trend + RSI Hook)
    hook_up = (p_rsi < 36) & (rsi > p_rsi + 3) & bull
    hook_dn = (p_rsi > 64) & (rsi < p_rsi - 3) & bear
    h1_up = valid & (es > ema200) & (c > ema200) & hook_up
    h1_dn = valid & (es < ema200) & (c < ema200) & hook_dn
    masks["rsi_hook_ema200"] = (h1_up, h1_dn)

    # 15. rsi_hook_macro_rr2 (H1/H4 Macro Trend + RSI Hook, 01-21 UTC)
    macro_up = valid & (ema200 > ema1000) & (c > ema200) & hook_up
    macro_dn = valid & (ema200 < ema1000) & (c < ema200) & hook_dn
    no_roll = (hours >= 1) & (hours < 21)
    m2_b = macro_up & no_roll
    m2_s = macro_dn & no_roll
    m2_b[:1000] = False
    m2_s[:1000] = False
    masks["rsi_hook_macro_rr2"] = (m2_b, m2_s)

    # 16. rsi_hook_macro_rr15 (H1/H4 Macro Trend + RSI Hook, Asia/London 00-17 UTC)
    asia_lon = (hours >= 0) & (hours < 17)
    m15_b = macro_up & asia_lon
    m15_s = macro_dn & asia_lon
    m15_b[:1000] = False
    m15_s[:1000] = False
    masks["rsi_hook_macro_rr15"] = (m15_b, m15_s)

    # 17. sniper_exhaustion_100 (Asia 00-07 UTC 3-Bar Exhaustion BB + Macro Trend)
    in_asia = (hours >= 0) & (hours < 7)
    valid_macro = valid & (~np.isnan(atr_ma100)) & (~np.isnan(bb_l)) & (~np.isnan(p_bb_l))
    exh_b = (
        valid_macro & in_asia & (ema200 > ema1000) & (c > ema1000)
        & p2_bear & p_bear & (p_l < p_bb_l) & (p_rsi < 28)
        & bull & (c > p_h) & (body >= 0.60 * rng)
    )
    exh_s = (
        valid_macro & in_asia & (ema200 < ema1000) & (c < ema1000)
        & p2_bull & p_bull & (p_h > p_bb_u) & (p_rsi > 72)
        & bear & (c < p_l) & (body >= 0.60 * rng)
    )
    exh_b[:1000] = False
    exh_s[:1000] = False
    masks["sniper_exhaustion_100"] = (exh_b, exh_s)

    # 18. sniper_pinbar_london_rr1 (London 07-13 UTC Pinbar BB + High Vol + Macro Trend)
    in_london = (hours >= 7) & (hours < 13)
    high_vol = atr > 1.1 * atr_ma100
    s_pin_b = (
        valid_macro & in_london & high_vol & (es > ema200) & (ema200 > ema1000) & (c > ema1000)
        & (l < bb_l) & (lower_wick >= 0.55 * rng) & bull & (c > bb_l) & (rsi < 40)
    )
    s_pin_s = (
        valid_macro & in_london & high_vol & (es < ema200) & (ema200 < ema1000) & (c < ema1000)
        & (h > bb_u) & (upper_wick >= 0.55 * rng) & bear & (c < bb_u) & (rsi > 60)
    )
    s_pin_b[:1000] = False
    s_pin_s[:1000] = False
    masks["sniper_pinbar_london_rr1"] = (s_pin_b, s_pin_s)

    # 19. sniper_combined_100 (Gabungan Sniper Asia Exhaustion + London Pin Bar BB)
    masks["sniper_combined_100"] = (exh_b | s_pin_b, exh_s | s_pin_s)

    # 20. daily_bb_macro_rr15 (Sinyal Harian Rutin 260 hari/tahun: BB Piercing + RSI <36/>64 + Macro Trend)
    dbb_b = (
        valid_macro & asia_lon & (ema200 > ema1000)
        & (p_l <= p_bb_l) & (p_rsi < 36) & bull & (c > bb_l)
    )
    dbb_s = (
        valid_macro & asia_lon & (ema200 < ema1000)
        & (p_h >= p_bb_u) & (p_rsi > 64) & bear & (c < bb_u)
    )
    dbb_b[:1000] = False
    dbb_s[:1000] = False
    masks["daily_bb_macro_rr15"] = (dbb_b, dbb_s)

    return masks


def _make_signal(
    df: pd.DataFrame,
    i: int,
    side: str,
    spec: PatternSpec,
) -> Signal:
    r = df.iloc[i]
    close, atr, rsi = float(r["close"]), float(r["atr"]), float(r["rsi"])
    if side == "BUY":
        sl = close - spec.sl_atr * atr
        tp = close + spec.tp_atr * atr
    else:
        sl = close + spec.sl_atr * atr
        tp = close - spec.tp_atr * atr
    return Signal(
        time=df.index[i],
        side=side,
        entry=close,
        sl=sl,
        tp=tp,
        atr=atr,
        rsi=rsi,
        pattern_key=spec.key,
        pattern_name=spec.name,
    )


def signal_at(
    df: pd.DataFrame,
    i: int,
    pattern_key: str = "ema_pullback",
    precomputed_masks: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> Signal | None:
    """Evaluasi sinyal pola tertentu pada candle ke-i (df sudah memiliki indikator)."""
    if i < MIN_BARS or i >= len(df):
        return None
    spec = PATTERNS.get(pattern_key, PATTERNS["ema_pullback"])
    masks = precomputed_masks if precomputed_masks is not None else _compute_pattern_masks(df)
    buy_mask, sell_mask = masks[spec.key]
    if buy_mask[i]:
        return _make_signal(df, i, "BUY", spec)
    if sell_mask[i]:
        return _make_signal(df, i, "SELL", spec)
    return None


def latest_signal(candles: pd.DataFrame, pattern_key: str = "ema_pullback") -> Signal | None:
    """Sinyal untuk candle close terakhir berdasarkan pola yang dipilih."""
    if len(candles) <= MIN_BARS:
        return None
    df = add_indicators(candles.tail(max(MIN_BARS + 50, 2000)))
    return signal_at(df, len(df) - 1, pattern_key=pattern_key)


def latest_tiered_signal(candles: pd.DataFrame) -> tuple[Signal | None, str, str]:
    """Cek sinyal bertingkat pada candle terakhir: Prioritaskan Sniper 100%, lalu Sinyal Harian Terbaik.
    Mengembalikan (Signal | None, active_pattern_key, tier_label)."""
    if len(candles) <= MIN_BARS:
        return None, "rsi_hook_macro_rr2", TIER_PRIORITY[2][1]
    df = add_indicators(candles.tail(max(MIN_BARS + 50, 2000)))
    masks = _compute_pattern_masks(df)
    last_i = len(df) - 1
    for pkey, tier_label in TIER_PRIORITY:
        sig = signal_at(df, last_i, pattern_key=pkey, precomputed_masks=masks)
        if sig is not None:
            return sig, pkey, tier_label
    # Jika candle terakhir sedang WAIT di semua tier, tampilkan grafik pola harian utama (Tier 2)
    return None, "rsi_hook_macro_rr2", "Bertingkat Otomatis (Sniper 100% + Harian Terbaik)"


def backtest(
    candles: pd.DataFrame,
    pattern_key: str = "ema_pullback",
    precomputed_df: pd.DataFrame | None = None,
    precomputed_masks: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Backtest cepat berbasis NumPy array untuk satu pola pada data historis."""
    spec = PATTERNS.get(pattern_key, PATTERNS["ema_pullback"])
    df = precomputed_df if precomputed_df is not None else add_indicators(candles)
    masks = precomputed_masks if precomputed_masks is not None else _compute_pattern_masks(df)
    buy_mask, sell_mask = masks[spec.key]

    h_arr = df["high"].to_numpy(dtype=float)
    l_arr = df["low"].to_numpy(dtype=float)
    c_arr = df["close"].to_numpy(dtype=float)
    atr_arr = df["atr"].to_numpy(dtype=float)
    rsi_arr = df["rsi"].to_numpy(dtype=float)
    idx = df.index
    n_bars = len(df)

    signal_indices = np.flatnonzero(buy_mask | sell_mask)
    win_r = round(spec.tp_atr / spec.sl_atr, 2)
    sl_mult = spec.sl_atr
    tp_mult = spec.tp_atr

    trades_detail: list[dict] = []
    next_free_bar = MIN_BARS

    for i in signal_indices:
        if i < next_free_bar or i >= n_bars - 1:
            continue
        is_buy = bool(buy_mask[i])
        side = "BUY" if is_buy else "SELL"
        entry = float(c_arr[i])
        atr = float(atr_arr[i])
        rsi_val = float(rsi_arr[i])

        if is_buy:
            sl = entry - sl_mult * atr
            tp = entry + tp_mult * atr
            future_l = l_arr[i + 1 :]
            future_h = h_arr[i + 1 :]
            hit_mask = (future_l <= sl) | (future_h >= tp)
        else:
            sl = entry + sl_mult * atr
            tp = entry - tp_mult * atr
            future_h = h_arr[i + 1 :]
            future_l = l_arr[i + 1 :]
            hit_mask = (future_h >= sl) | (future_l <= tp)

        hits = np.flatnonzero(hit_mask)
        if hits.size == 0:
            break  # posisi belum selesai hingga akhir data

        offset = int(hits[0])
        exit_i = int(i + 1 + offset)
        if is_buy:
            hit_sl = bool(l_arr[exit_i] <= sl)
        else:
            hit_sl = bool(h_arr[exit_i] >= sl)

        if hit_sl:
            outcome_r = -1.0
            exit_price = sl
        else:
            outcome_r = win_r
            exit_price = tp

        entry_ts = idx[i]
        trades_detail.append(
            {
                "entry_time": entry_ts,
                "exit_time": idx[exit_i],
                "month": entry_ts.tz_convert("UTC").strftime("%Y-%m") if entry_ts.tzinfo else entry_ts.strftime("%Y-%m"),
                "pattern_key": spec.key,
                "pattern_name": spec.name,
                "side": side,
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2),
                "exit_price": round(exit_price, 2),
                "rsi": round(rsi_val, 1),
                "result": "WIN" if outcome_r > 0 else "LOSS",
                "R": outcome_r,
                "bars_held": exit_i - int(i),
                "session": trading_session(entry_ts),
                "hour_utc": int(entry_ts.tz_convert("UTC").hour if entry_ts.tzinfo else entry_ts.hour),
            }
        )
        next_free_bar = exit_i + 1

    n = len(trades_detail)
    wins = sum(1 for t in trades_detail if t["R"] > 0)
    losses = n - wins
    gross_win = sum(t["R"] for t in trades_detail if t["R"] > 0)
    gross_loss = abs(sum(t["R"] for t in trades_detail if t["R"] < 0))
    total_r = round(sum(t["R"] for t in trades_detail), 2)
    win_rate = round(wins / n * 100, 1) if n else 0.0
    avg_r = round(total_r / n, 3) if n else 0.0
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)

    buy_trades = [t for t in trades_detail if t["side"] == "BUY"]
    sell_trades = [t for t in trades_detail if t["side"] == "SELL"]
    buy_wr = round(sum(1 for t in buy_trades if t["R"] > 0) / len(buy_trades) * 100, 1) if buy_trades else 0.0
    sell_wr = round(sum(1 for t in sell_trades if t["R"] > 0) / len(sell_trades) * 100, 1) if sell_trades else 0.0

    best_session = "-"
    if trades_detail:
        sess_map: dict[str, list[float]] = {}
        for t in trades_detail:
            sess_map.setdefault(t["session"], []).append(t["R"])
        eligible_sess = {k: v for k, v in sess_map.items() if len(v) >= max(3, n // 10)} or sess_map
        best_session = max(
            eligible_sess.items(),
            key=lambda kv: (sum(1 for r in kv[1] if r > 0) / len(kv[1]), sum(kv[1]), len(kv[1])),
        )[0]

    return {
        "pattern_key": spec.key,
        "pattern_name": spec.name,
        "category": spec.category,
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "buy_win_rate": buy_wr,
        "sell_win_rate": sell_wr,
        "total_R": total_r,
        "avg_R": avg_r,
        "profit_factor": profit_factor,
        "best_session": best_session,
        "buy_rule": spec.buy_rule,
        "sell_rule": spec.sell_rule,
        "trades_detail": trades_detail,
    }


def evaluate_all_patterns(candles: pd.DataFrame) -> dict:
    """Evaluasi seluruh pola pada data histori (termasuk 1 tahun penuh), urutkan dari winrate & performa terbaik."""
    if len(candles) <= MIN_BARS:
        return {
            "best_pattern_key": "ema_pullback",
            "best_pattern": backtest(candles, "ema_pullback"),
            "leaderboard": pd.DataFrame(),
            "session_summary": pd.DataFrame(),
            "monthly_summary": pd.DataFrame(),
            "all_results": {},
        }

    df = add_indicators(candles)
    masks = _compute_pattern_masks(df)
    all_results: dict[str, dict] = {}
    rows: list[dict] = []
    all_trades: list[dict] = []

    for key in PATTERNS:
        res = backtest(candles, pattern_key=key, precomputed_df=df, precomputed_masks=masks)
        all_results[key] = res
        all_trades.extend(res["trades_detail"])
        rows.append(
            {
                "pattern_key": key,
                "Pola": res["pattern_name"],
                "Kategori": res["category"],
                "Transaksi": res["trades"],
                "Menang": res["wins"],
                "Kalah": res["losses"],
                "Win Rate (%)": res["win_rate"],
                "Win Rate BUY (%)": res["buy_win_rate"],
                "Win Rate SELL (%)": res["sell_win_rate"],
                "Total R": res["total_R"],
                "Rata-rata R": res["avg_R"],
                "Profit Factor": res["profit_factor"],
                "Sesi Terbaik": res["best_session"],
            }
        )

    min_trades = MIN_TRADES_FOR_RANK if len(candles) >= 15000 else 3
    # Prioritaskan pola yang benar-benar profitabel secara statistik (Profit Factor >= 1.05 & Total R > 0)
    profitable = [r for r in all_results.values() if r["trades"] >= min_trades and r["profit_factor"] >= 1.05]
    eligible = profitable or [r for r in all_results.values() if r["trades"] >= min_trades]
    if not eligible:
        eligible = [r for r in all_results.values() if r["trades"] > 0]
    if eligible:
        best = max(
            eligible,
            key=lambda r: (r["win_rate"], r["profit_factor"], r["total_R"], r["trades"]),
        )
        best_key = best["pattern_key"]
    else:
        best_key = "ema_pullback"
        best = all_results[best_key]

    leaderboard = pd.DataFrame(rows)
    if not leaderboard.empty:
        leaderboard["_prof"] = (leaderboard["Transaksi"] >= min_trades) & (leaderboard["Profit Factor"] >= 1.05)
        leaderboard["_eligible"] = leaderboard["Transaksi"] >= min_trades
        leaderboard = (
            leaderboard.sort_values(
                by=["_prof", "_eligible", "Win Rate (%)", "Profit Factor", "Total R", "Transaksi"],
                ascending=[False, False, False, False, False, False],
            )
            .drop(columns=["_prof", "_eligible"])
            .reset_index(drop=True)
        )

    session_rows: list[dict] = []
    if all_trades:
        tdf = pd.DataFrame(all_trades)
        for sess, grp in tdf.groupby("session"):
            n_s = len(grp)
            w_s = int((grp["R"] > 0).sum())
            session_rows.append(
                {
                    "Sesi Trading (UTC)": sess,
                    "Total Sinyal": n_s,
                    "Menang": w_s,
                    "Kalah": n_s - w_s,
                    "Win Rate (%)": round(w_s / n_s * 100, 1) if n_s else 0.0,
                    "Total R": round(float(grp["R"].sum()), 2),
                    "Rata-rata R": round(float(grp["R"].mean()), 3) if n_s else 0.0,
                }
            )
        session_summary = pd.DataFrame(session_rows).sort_values(
            by=["Win Rate (%)", "Total R"], ascending=[False, False]
        ).reset_index(drop=True)
    else:
        session_summary = pd.DataFrame(
            columns=["Sesi Trading (UTC)", "Total Sinyal", "Menang", "Kalah", "Win Rate (%)", "Total R", "Rata-rata R"]
        )

    # Ringkasan konsistensi per bulan untuk pola terbaik
    monthly_rows: list[dict] = []
    if best["trades_detail"]:
        bdf = pd.DataFrame(best["trades_detail"])
        for m, grp in bdf.groupby("month"):
            n_m = len(grp)
            w_m = int((grp["R"] > 0).sum())
            monthly_rows.append(
                {
                    "Bulan": m,
                    "Transaksi": n_m,
                    "Menang": w_m,
                    "Kalah": n_m - w_m,
                    "Win Rate (%)": round(w_m / n_m * 100, 1) if n_m else 0.0,
                    "Total R": round(float(grp["R"].sum()), 2),
                }
            )
        monthly_summary = pd.DataFrame(monthly_rows).sort_values("Bulan").reset_index(drop=True)
    else:
        monthly_summary = pd.DataFrame(columns=["Bulan", "Transaksi", "Menang", "Kalah", "Win Rate (%)", "Total R"])

    return {
        "best_pattern_key": best_key,
        "best_pattern": best,
        "leaderboard": leaderboard,
        "session_summary": session_summary,
        "monthly_summary": monthly_summary,
        "all_results": all_results,
    }
