"""Penyimpanan riwayat candle XAU/USD M5 berbasis SQLite dan sinkronisasi Twelve Data (termasuk backfill 1 tahun)."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from strategy import MIN_BARS, evaluate_all_patterns

API_URL = "https://api.twelvedata.com/time_series"
DB_PATH = Path(__file__).resolve().parent / "data" / "history.db"


def fetch_candles(
    api_key: str,
    outputsize: int = 500,
    end_date: str | None = None,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Ambil data candle 5 menit XAU/USD yang sudah close dari Twelve Data."""
    params: dict[str, str | int] = {
        "symbol": "XAU/USD",
        "interval": "5min",
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": api_key,
    }
    if end_date:
        params["end_date"] = end_date
    if start_date:
        params["start_date"] = start_date

    response = requests.get(API_URL, params=params, timeout=20)
    if response.status_code == 429:
        err = ValueError("Rate limit 429 Too Many Requests")
        setattr(err, "api_code", 429)
        raise err
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") == "error" or "values" not in payload:
        code = payload.get("code")
        msg = payload.get("message", "Respons API tidak memiliki data candle.")
        err = ValueError(msg)
        setattr(err, "api_code", code)
        raise err
    df = pd.DataFrame(payload["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="raise")
    df = df.set_index("datetime").sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    df = df[["open", "high", "low", "close"]]
    df = df[~df.index.duplicated(keep="last")].dropna()
    # Twelve Data timestamps identify the beginning of each candle.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(minutes=5) <= now]
    if end_date is None and len(df) <= MIN_BARS:
        raise ValueError(f"Data candle yang sudah selesai harus lebih dari {MIN_BARS} bar.")
    return df


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles_m5 (
            datetime TEXT PRIMARY KEY,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            saved_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS signal_logs (
            datetime TEXT NOT NULL,
            pattern_key TEXT NOT NULL,
            side TEXT NOT NULL,
            entry REAL NOT NULL,
            sl REAL NOT NULL,
            tp REAL NOT NULL,
            rsi REAL NOT NULL,
            atr REAL NOT NULL,
            logged_at TEXT NOT NULL,
            PRIMARY KEY (datetime, pattern_key)
        )
        """
    )
    return conn


def save_candles(df: pd.DataFrame, db_path: Path = DB_PATH) -> int:
    """Simpan atau perbarui candle ke SQLite dan kembalikan jumlah candle baru yang bertambah."""
    if df.empty:
        return 0
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()
    records = [
        (
            ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S+00:00"),
            float(row["open"]),
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
            now_iso,
        )
        for ts, row in df.iterrows()
    ]
    with _connect(db_path) as conn:
        before = conn.execute("SELECT COUNT(*) FROM candles_m5").fetchone()[0]
        conn.executemany(
            """
            INSERT INTO candles_m5 (datetime, open, high, low, close, saved_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(datetime) DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                saved_at = excluded.saved_at
            """,
            records,
        )
        after = conn.execute("SELECT COUNT(*) FROM candles_m5").fetchone()[0]
    return max(0, after - before)


def load_candles(db_path: Path = DB_PATH, limit: int | None = None) -> pd.DataFrame:
    """Muat seluruh riwayat candle dari SQLite, terurut naik berdasarkan waktu UTC."""
    if not db_path.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    query = "SELECT datetime, open, high, low, close FROM candles_m5 ORDER BY datetime ASC"
    if limit is not None and limit > 0:
        query = (
            "SELECT datetime, open, high, low, close FROM ("
            "SELECT datetime, open, high, low, close FROM candles_m5 "
            f"ORDER BY datetime DESC LIMIT {int(limit)}"
            ") ORDER BY datetime ASC"
        )
    with _connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime").sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    return df[["open", "high", "low", "close"]]


def log_signal(sig, db_path: Path = DB_PATH) -> None:
    """Catat sinyal yang muncul ke tabel signal_logs."""
    if sig is None:
        return
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()
    ts_str = pd.Timestamp(sig.time).tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S+00:00")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO signal_logs
            (datetime, pattern_key, side, entry, sl, tp, rsi, atr, logged_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_str,
                getattr(sig, "pattern_key", "ema_pullback"),
                sig.side,
                float(sig.entry),
                float(sig.sl),
                float(sig.tp),
                float(sig.rsi),
                float(sig.atr),
                now_iso,
            ),
        )


def history_summary(db_path: Path = DB_PATH) -> dict:
    """Ringkasan jumlah data dan rentang tanggal yang tersimpan di database."""
    if not db_path.exists():
        return {"count": 0, "start": None, "end": None, "days": 0.0}
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*), MIN(datetime), MAX(datetime) FROM candles_m5"
        ).fetchone()
    count = int(row[0] or 0)
    if count == 0 or not row[1] or not row[2]:
        return {"count": 0, "start": None, "end": None, "days": 0.0}
    start = pd.to_datetime(row[1], utc=True)
    end = pd.to_datetime(row[2], utc=True)
    days = round((end - start).total_seconds() / 86400.0, 1)
    return {"count": count, "start": start, "end": end, "days": days}


def backfill_history(
    api_key: str,
    days: int = 365,
    db_path: Path = DB_PATH,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Tarik data historis mundur bertahap (5000 candle per batch) hingga mencakup `days` hari."""
    def emit(msg: str) -> None:
        if on_progress:
            on_progress(msg)
        else:
            print(msg, flush=True)

    # 1. Pastikan data terbaru sudah ditarik lebih dulu bila belum up-to-date
    info = history_summary(db_path)
    now_utc = pd.Timestamp.now(tz="UTC")
    if info["end"] is None or (now_utc - info["end"]) > pd.Timedelta(minutes=15):
        for _ in range(3):
            try:
                latest_df = fetch_candles(api_key, outputsize=5000)
                added = save_candles(latest_df, db_path=db_path)
                emit(f"[Batch terbaru] {len(latest_df)} candle ({latest_df.index[0]} s/d {latest_df.index[-1]}), +{added} baru.")
                break
            except ValueError as exc:
                if getattr(exc, "api_code", None) == 429 or "run out of API credits" in str(exc):
                    emit("Rate limit API per menit tercapai pada batch terbaru, menunggu 61 detik...")
                    time.sleep(61)
                else:
                    raise
        info = history_summary(db_path)
    if info["end"] is None or info["start"] is None:
        return info

    target_start = info["end"] - pd.Timedelta(days=days)
    cursor_end = info["start"] - pd.Timedelta(minutes=5)
    batch_num = 1
    max_batches = 30  # ~30 * 17.3 hari > 500 hari

    while cursor_end > target_start and batch_num <= max_batches:
        end_str = cursor_end.strftime("%Y-%m-%d %H:%M:%S")
        try:
            batch_df = fetch_candles(api_key, outputsize=5000, end_date=end_str)
        except ValueError as exc:
            if getattr(exc, "api_code", None) == 429 or "run out of API credits" in str(exc):
                emit(f"Rate limit Twelve Data tercapai (batch {batch_num}), menunggu 61 detik agar kuota menit berikutnya terbuka...")
                time.sleep(61)
                continue
            emit(f"Berhenti pada {end_str}: {exc}")
            break

        if batch_df.empty:
            emit(f"Tidak ada data lebih lama sebelum {end_str}.")
            break

        added = save_candles(batch_df, db_path=db_path)
        oldest = batch_df.index[0]
        newest = batch_df.index[-1]
        info = history_summary(db_path)
        emit(
            f"[Batch {batch_num}] {oldest:%Y-%m-%d %H:%M} s/d {newest:%Y-%m-%d %H:%M} UTC "
            f"(+{added} baru | Total: {info['count']:,} candle, ~{info['days']} hari)"
        )

        if oldest >= cursor_end or len(batch_df) < 10:
            emit("Batas awal data historis penyedia telah tercapai.")
            break

        cursor_end = oldest - pd.Timedelta(minutes=5)
        batch_num += 1

    return history_summary(db_path)


if __name__ == "__main__":
    import sys
    from dotenv import dotenv_values

    env_path = Path(__file__).resolve().parent / ".env"
    api_key = (dotenv_values(env_path).get("TWELVE_DATA_API_KEY") or "").strip()
    days_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 365
    if api_key and api_key != "your_api_key_here":
        backfill_history(api_key, days=days_arg)
    candles = load_candles()
    info = history_summary()
    print(f"\nTotal database: {info['count']:,} candle | {info['start']} s/d {info['end']} (~{info['days']} hari)")
    if len(candles) > MIN_BARS:
        res = evaluate_all_patterns(candles)
        print("\n=== PERINGKAT WINRATE POLA (1 TAHUN) ===")
        print(res["leaderboard"].to_string(index=False))
        print("\n=== PERFORMA SESI WAKTU (UTC) ===")
        print(res["session_summary"].to_string(index=False))
        if "monthly_summary" in res and not res["monthly_summary"].empty:
            print("\n=== KONSISTENSI BULANAN POLA TERBAIK ===")
            print(res["monthly_summary"].to_string(index=False))
        best = res["best_pattern"]
        print(
            f"\n>>> REKOMENDASI POLA OPEN POSISI TERBAIK: {best['pattern_name']} "
            f"(Win Rate: {best['win_rate']}%, Transaksi: {best['trades']}, Total R: {best['total_R']:+}R, "
            f"Profit Factor: {best['profit_factor']}, Sesi Terbaik: {best['best_session']})"
        )
