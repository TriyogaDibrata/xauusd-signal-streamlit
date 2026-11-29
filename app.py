"""XAU/USD 5-minute signal monitor; run: streamlit run app.py"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dotenv import dotenv_values
from plotly.subplots import make_subplots
import requests
import streamlit as st

from history import (
    DB_PATH,
    backfill_history,
    fetch_candles,
    history_summary,
    load_candles,
    log_signal,
    save_candles,
)
from strategy import (
    MIN_BARS,
    PATTERNS,
    TIER_PRIORITY,
    add_indicators,
    evaluate_all_patterns,
    latest_signal,
    latest_tiered_signal,
)


st.set_page_config(page_title="XAU/USD M5 Signal", layout="wide")
st.title("XAU/USD · Sinyal 5 Menit & Pembelajaran Pola Historis")
st.caption("Analisis edukasi berbasis riwayat candle tersimpan · Tidak terhubung ke akun broker")
st.warning("Sinyal bukan nasihat investasi atau jaminan keuntungan. XAU/USD volatil; uji di akun demo dan pertimbangkan spread, slippage, berita, serta risiko leverage.")

# Load existing SQLite history on startup if session_state has no candles yet
if "candles" not in st.session_state:
    stored = load_candles()
    if len(stored) > MIN_BARS:
        st.session_state["candles"] = stored
        st.session_state["last_success"] = pd.Timestamp.now(tz="UTC")
        st.session_state["new_candles_saved"] = 0

with st.sidebar:
    st.header("Pengaturan")
    api_key = (dotenv_values(Path(__file__).resolve().parent / ".env").get("TWELVE_DATA_API_KEY") or "").strip()
    st.caption("API key dibaca dari file .env lokal.")
    outputsize = st.number_input("Jumlah candle per ambil API", min_value=150, max_value=5000, value=500, step=100)
    pattern_options = ["AUTO_TIER", "AUTO"] + list(PATTERNS.keys())
    selected_pattern_mode = st.selectbox(
        "Mode Pola Open Posisi",
        options=pattern_options,
        format_func=lambda k: (
            "Bertingkat Otomatis (Prioritas Sniper 100% + Sinyal Harian Rutin)"
            if k == "AUTO_TIER"
            else (
                "Otomatis Hanya Pola #1 Winrate Tertinggi"
                if k == "AUTO"
                else f"{PATTERNS[k].name} ({PATTERNS[k].category})"
            )
        ),
    )
    automatic = st.checkbox("Polling otomatis candle 5 menit", value=True)
    notify = st.checkbox("Notifikasi macOS", value=True, disabled=sys.platform != "darwin")
    load = st.button("Ambil / perbarui & simpan histori", type="primary")
    fetch_max = st.button("Tarik histori maksimum (5000 candle)")
    fetch_year = st.button("Tarik histori 1 tahun penuh (365 hari)")
    st.caption("Setiap pengambilan data otomatis disimpan dan digabungkan ke database SQLite lokal (`data/history.db`).")

    db_info = history_summary()
    st.divider()
    st.subheader("Database Histori")
    st.caption(f"Lokasi: `{DB_PATH.relative_to(Path(__file__).resolve().parent)}`")
    st.metric("Total candle tersimpan", f"{db_info['count']:,}")
    if db_info["start"] is not None and db_info["end"] is not None:
        st.caption(
            f"Rentang: **{db_info['start']:%Y-%m-%d %H:%M}** s/d **{db_info['end']:%Y-%m-%d %H:%M} UTC** "
            f"(~{db_info['days']} hari)"
        )

# A server-side fragment checks the elapsed interval, then reruns the entire app
# so charts, indicators, signal and backtest all consume the newly fetched data.
POLL_SECONDS = 15        # how often the server checks whether a fetch is due
CLOSE_DELAY = 10         # seconds after a 5-minute boundary before asking the API
RETRY_GAP = 30           # seconds between retries when the new candle is not published yet


def poll_due(now: pd.Timestamp) -> bool:
    """Due when a new 5-minute candle should exist but is not in memory yet.

    API calls are bounded: up to 3 attempts per candle boundary while data is
    fresh, only 1 when data is already stale (market closed), to protect quota.
    """
    boundary = now.floor("5min")
    if now - boundary < pd.Timedelta(seconds=CLOSE_DELAY):
        return False
    if st.session_state.get("poll_boundary") != boundary:
        st.session_state["poll_boundary"] = boundary
        st.session_state["poll_attempts"] = 0
    candles = st.session_state.get("candles")
    last_attempt = st.session_state.get("last_attempt")
    if last_attempt is None:
        return True
    if candles is not None and candles.index[-1] >= boundary - pd.Timedelta(minutes=5):
        return False  # latest closed candle already loaded
    fresh = candles is not None and now - candles.index[-1] <= pd.Timedelta(minutes=15)
    max_attempts = 3 if fresh else 1
    return (st.session_state["poll_attempts"] < max_attempts
            and now - last_attempt >= pd.Timedelta(seconds=RETRY_GAP))


@st.fragment(run_every=POLL_SECONDS if automatic and api_key else None)
def monitor():
    if automatic and api_key:
        now = pd.Timestamp.now(tz="UTC")
        if poll_due(now):
            # Record the attempt before rerunning so the next run cannot loop.
            st.session_state["last_attempt"] = now
            st.session_state["poll_attempts"] = st.session_state.get("poll_attempts", 0) + 1
            st.session_state["auto_fetch_due"] = True
            st.rerun(scope="app")

monitor()
should_fetch = load or fetch_max or fetch_year or st.session_state.pop("auto_fetch_due", False)
if should_fetch:
    st.session_state["last_attempt"] = pd.Timestamp.now(tz="UTC")
    st.session_state["poll_attempts"] = st.session_state.get("poll_attempts", 0) + (1 if (load or fetch_max or fetch_year) else 0)
    if not api_key:
        st.error("Isi TWELVE_DATA_API_KEY di file .env terlebih dahulu.")
    else:
        try:
            if fetch_year:
                status_box = st.empty()
                with st.spinner("Menarik histori 1 tahun penuh secara bertahap ke SQLite…"):
                    before_cnt = history_summary()["count"]
                    backfill_history(api_key, days=365, on_progress=lambda m: status_box.info(m))
                    candles = load_candles()
                    added = max(0, len(candles) - before_cnt)
                status_box.empty()
            else:
                req_size = 5000 if fetch_max else int(outputsize)
                with st.spinner(f"Mengambil {req_size} candle & menyimpan ke histori…"):
                    fetched = fetch_candles(api_key, req_size)
                    added = save_candles(fetched)
                    candles = load_candles()
            st.session_state["candles"] = candles
            st.session_state["new_candles_saved"] = added
            st.session_state["last_success"] = pd.Timestamp.now(tz="UTC")
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            # Tetap gunakan data dari database SQLite bila pengambilan API gagal
            stored = load_candles()
            if len(stored) > MIN_BARS:
                st.session_state["candles"] = stored
            else:
                st.session_state.pop("candles", None)
            if isinstance(exc, requests.RequestException):
                st.error("Gagal menghubungi Twelve Data. Periksa koneksi, paket, dan API key Anda.")
            else:
                st.error(f"Gagal memproses data: {exc}")

if "candles" not in st.session_state:
    st.info("Isi TWELVE_DATA_API_KEY di file .env untuk memulai pemantauan dan menyimpan histori.")
    st.stop()

candles = st.session_state["candles"]
latest_time = candles.index[-1]
earliest_time = candles.index[0]

# Evaluasi seluruh pola dari seluruh histori candle yang tersimpan
pattern_eval = evaluate_all_patterns(candles)
best_pattern_key = pattern_eval["best_pattern_key"]
best_pattern_res = pattern_eval["best_pattern"]

tier_badge = None
if selected_pattern_mode == "AUTO_TIER":
    sig, active_pattern_key, tier_badge = latest_tiered_signal(candles)
elif selected_pattern_mode == "AUTO":
    active_pattern_key = best_pattern_key
    sig = latest_signal(candles, pattern_key=active_pattern_key)
else:
    active_pattern_key = selected_pattern_mode
    sig = latest_signal(candles, pattern_key=active_pattern_key)

active_pattern_res = pattern_eval["all_results"].get(active_pattern_key, best_pattern_res)
active_spec = PATTERNS[active_pattern_key]


@st.fragment(run_every=60)
def candle_status():
    added = st.session_state.get("new_candles_saved", 0)
    st.caption(
        f"Sinkronisasi terakhir: {st.session_state['last_success']:%Y-%m-%d %H:%M:%S} UTC · "
        f"Total histori: **{len(candles):,} candle** ({earliest_time:%Y-%m-%d %H:%M} s/d {latest_time:%Y-%m-%d %H:%M} UTC, "
        f"+{added} candle baru disimpan)"
    )
    age = pd.Timestamp.now(tz="UTC") - (latest_time + pd.Timedelta(minutes=5))
    is_stale = age > pd.Timedelta(minutes=10)
    if st.session_state.get("displayed_stale", is_stale) != is_stale:
        st.session_state["displayed_stale"] = is_stale
        st.rerun(scope="app")
    st.caption(
        f"Candle terakhir: {latest_time:%Y-%m-%d %H:%M} UTC (awal candle), selesai 5 menit kemudian. "
        f"Usia setelah close: {max(0, int(age.total_seconds() // 60))} menit."
    )


age = pd.Timestamp.now(tz="UTC") - (latest_time + pd.Timedelta(minutes=5))
stale = age > pd.Timedelta(minutes=10)
st.session_state["displayed_stale"] = stale
candle_status()
if stale:
    st.warning("Data terakhir sudah lebih dari 10 menit setelah candle ditutup. Jangan gunakan sebagai sinyal eksekusi saat ini; pasar mungkin tutup atau data tertunda.")

if sig is not None:
    log_signal(sig)

# Notify at most once per signal candle per Streamlit session, including on manual refresh.
if should_fetch and not stale and sig:
    signal_id = (str(sig.time), sig.side, sig.pattern_key)
    if signal_id != st.session_state.get("last_notified_signal"):
        st.session_state["last_notified_signal"] = signal_id
        if notify and sys.platform == "darwin":
            message = (f"[{sig.pattern_name}] {sig.side} XAU/USD M5 | Entry {sig.entry:.2f} | "
                       f"SL {sig.sl:.2f} | TP {sig.tp:.2f}")
            script = 'on run argv\n display notification (item 1 of argv) with title "Sinyal XAU/USD M5" sound name "Default"\nend run'
            try:
                result = subprocess.run(["osascript", "-e", script, message], capture_output=True, timeout=5, check=False)
                if result.returncode:
                    st.warning("Notifikasi macOS gagal dikirim. Periksa pengaturan notifikasi sistem.")
            except (OSError, subprocess.TimeoutExpired):
                st.warning("Notifikasi macOS gagal dikirim. Periksa pengaturan notifikasi sistem.")
        st.toast(f"Sinyal baru ({sig.pattern_name}): {sig.side} XAU/USD M5")

# Ringkasan Pola Terbaik & Sinyal Saat Ini
st.success(
    f"**Pola Winrate Terbaik dari Histori ({len(candles):,} candle):** `{best_pattern_res['pattern_name']}` — "
    f"**Win Rate {best_pattern_res['win_rate']}%** ({best_pattern_res['wins']}W / {best_pattern_res['losses']}L dari "
    f"{best_pattern_res['trades']} transaksi, Total **{best_pattern_res['total_R']:+}R**, "
    f"Sesi Terbaik: **{best_pattern_res['best_session']}**)"
)

if stale:
    st.subheader(f"Sinyal saat ini ({active_spec.name}): TIDAK TERSEDIA — data kedaluwarsa")
elif sig:
    tier_info = f" · [{tier_badge}]" if tier_badge else ""
    st.subheader(f"Sinyal Open Posisi: {sig.side} · Pola: {sig.pattern_name}{tier_info}")
    st.caption("Entry referensi adalah harga close candle selesai terakhir, bukan jaminan harga eksekusi.")
    cols = st.columns(5)
    for col, label, value in zip(
        cols,
        ("Entry referensi", "Stop loss", "Take profit", "RSI", "Winrate Pola"),
        (f"{sig.entry:.2f}", f"{sig.sl:.2f}", f"{sig.tp:.2f}", f"{sig.rsi:.2f}", f"{active_pattern_res['win_rate']}%"),
    ):
        col.metric(label, value)
else:
    mode_label = tier_badge if tier_badge else active_spec.name
    st.subheader(f"Sinyal Open Posisi: WAIT · Mode Aktif: {mode_label}")
    st.write(
        f"Candle terakhir (`{latest_time:%Y-%m-%d %H:%M} UTC`) belum memenuhi syarat BUY maupun SELL pada Tier Sniper maupun Tier Harian."
    )

# Cek apakah ada sinyal di pola lain pada candle terakhir
other_active_signals = []
for k in PATTERNS:
    if k == active_pattern_key:
        continue
    s_other = latest_signal(candles, pattern_key=k)
    if s_other is not None:
        other_active_signals.append(
            f"**{s_other.side}** pada `{s_other.pattern_name}` (Winrate historis: {pattern_eval['all_results'][k]['win_rate']}%)"
        )
if other_active_signals:
    st.info("Sinyal pola lain pada candle terakhir: " + " · ".join(other_active_signals))

st.subheader("Grafik XAU/USD · 5 menit & Titik Entry Pola Aktif")
df = add_indicators(candles)
max_chart_bars = min(len(df), 2000)
slider_opts = sorted({x for x in [50, 100, 200, 500, 1000, max_chart_bars] if x <= len(df)})
if not slider_opts:
    slider_opts = [len(df)]
default_opt = 200 if 200 in slider_opts else slider_opts[-1]
chart_count = st.select_slider("Jumlah candle pada grafik", options=slider_opts, value=default_opt)
view = df.tail(chart_count)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                    row_heights=[0.72, 0.28], subplot_titles=(f"Harga, Moving Average & Riwayat Sinyal ({active_spec.name})", "RSI (14)"))
fig.add_trace(go.Candlestick(x=view.index, open=view["open"], high=view["high"],
                             low=view["low"], close=view["close"], name="OHLC"), row=1, col=1)
for column, label, color, dash in [("ema_fast", "EMA 20", "#2a78d6", "solid"),
                                    ("ema_slow", "EMA 50", "#eb6834", "dash"),
                                    ("ma100", "SMA 100", "#1baf7a", "dot")]:
    fig.add_trace(go.Scatter(x=view.index, y=view[column], name=label,
                             line=dict(color=color, width=2, dash=dash)), row=1, col=1)

# Tandai histori transaksi WIN/LOSS dari pola aktif pada grafik
active_trades = [
    t for t in active_pattern_res["trades_detail"]
    if view.index[0] <= t["entry_time"] <= view.index[-1]
]
if active_trades:
    buy_wins = [t for t in active_trades if t["side"] == "BUY" and t["result"] == "WIN"]
    buy_losses = [t for t in active_trades if t["side"] == "BUY" and t["result"] == "LOSS"]
    sell_wins = [t for t in active_trades if t["side"] == "SELL" and t["result"] == "WIN"]
    sell_losses = [t for t in active_trades if t["side"] == "SELL" and t["result"] == "LOSS"]
    for group, name, symbol, color in [
        (buy_wins, "BUY (WIN)", "triangle-up", "#129e52"),
        (buy_losses, "BUY (LOSS)", "triangle-up-open", "#d9534f"),
        (sell_wins, "SELL (WIN)", "triangle-down", "#129e52"),
        (sell_losses, "SELL (LOSS)", "triangle-down-open", "#d9534f"),
    ]:
        if group:
            fig.add_trace(
                go.Scatter(
                    x=[t["entry_time"] for t in group],
                    y=[t["entry"] for t in group],
                    mode="markers",
                    name=name,
                    marker=dict(symbol=symbol, size=11, color=color, line=dict(width=1.5, color=color)),
                ),
                row=1,
                col=1,
            )

fig.add_trace(go.Scatter(x=view.index, y=view["rsi"], name="RSI 14",
                         line=dict(color="#6250d6", width=2)), row=2, col=1)
fig.add_hline(y=50, line_dash="dash", line_color="#52514e", annotation_text="RSI 50", row=2, col=1)
fig.update_yaxes(title_text="Harga USD", row=1, col=1)
fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
fig.update_xaxes(title_text="Waktu UTC", row=2, col=1)
fig.update_layout(height=700, template="plotly_white", hovermode="x unified",
                  xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08),
                  margin=dict(l=10, r=10, t=70, b=10))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Peringkat Winrate Pola dari Data Histori")
st.caption(
    "Setiap pola diuji pada seluruh riwayat candle yang tersimpan di `data/history.db` (masuk saat close candle sinyal, "
    "satu posisi per pola pada satu waktu, jika SL & TP tersentuh di candle yang sama diasumsikan SL)."
)
leaderboard_df = pattern_eval["leaderboard"].drop(columns=["pattern_key"], errors="ignore")
st.dataframe(leaderboard_df, use_container_width=True, hide_index=True)

col_a, col_b = st.columns(2)
with col_a:
    st.subheader(f"Performa Pola Aktif: {active_spec.name}")
    mcols = st.columns(4)
    mcols[0].metric("Transaksi selesai", active_pattern_res["trades"])
    mcols[1].metric("Win rate", f"{active_pattern_res['win_rate']}%")
    mcols[2].metric("Total R", f"{active_pattern_res['total_R']:+}")
    mcols[3].metric("Profit Factor", active_pattern_res["profit_factor"])
    st.markdown(
        f"- **Aturan BUY:** {active_spec.buy_rule}\n"
        f"- **Aturan SELL:** {active_spec.sell_rule}\n"
        f"- **Win Rate BUY:** `{active_pattern_res['buy_win_rate']}%` · **Win Rate SELL:** `{active_pattern_res['sell_win_rate']}%`\n"
        f"- **Sesi Waktu Terbaik:** `{active_pattern_res['best_session']}`"
    )

with col_b:
    st.subheader("Winrate Berdasarkan Sesi Waktu (UTC)")
    st.caption("Akumulasi performa sinyal berdasarkan jam/sesi pasar untuk melihat waktu open posisi paling optimal.")
    st.dataframe(pattern_eval["session_summary"], use_container_width=True, hide_index=True)

if "monthly_summary" in pattern_eval and not pattern_eval["monthly_summary"].empty:
    st.subheader(f"Konsistensi Per Bulan — {best_pattern_res['pattern_name']}")
    st.caption("Evaluasi konsistensi profitabilitas pola terbaik dari bulan ke bulan sepanjang histori 1 tahun.")
    st.dataframe(pattern_eval["monthly_summary"], use_container_width=True, hide_index=True)

with st.expander(f"Riwayat Transaksi Detail — {active_spec.name} ({len(active_pattern_res['trades_detail'])} transaksi)"):
    if active_pattern_res["trades_detail"]:
        t_df = pd.DataFrame(active_pattern_res["trades_detail"]).sort_values("entry_time", ascending=False)
        st.dataframe(t_df, use_container_width=True, hide_index=True)
    else:
        st.write("Belum ada transaksi selesai untuk pola ini pada rentang histori saat ini.")

st.subheader("Data Histori Candle & Indikator Terbaru")
st.dataframe(df.tail(30).sort_index(ascending=False).round(3), use_container_width=True)

with st.expander("Katalog Lengkap Semua Pola yang Dipelajari"):
    for spec in PATTERNS.values():
        st.markdown(
            f"**{spec.name}** (`{spec.category}`)\n"
            f"- **BUY:** {spec.buy_rule}\n"
            f"- **SELL:** {spec.sell_rule}\n"
            f"- **Target Risiko:** SL `{spec.sl_atr} × ATR(14)` · TP `{spec.tp_atr} × ATR(14)`"
        )
