# XAU/USD M5 Signal & Pattern History Analyzer

Aplikasi lokal Streamlit untuk memantau sinyal berbasis candle XAU/USD 5 menit dari Twelve Data, menyimpan seluruh riwayat candle beserta tanggal & waktunya ke database SQLite lokal (`data/history.db`), serta mempelajari dan membandingkan winrate berbagai pola untuk menentukan pola Open Posisi terbaik. Tidak menempatkan order dan bukan nasihat investasi.

## Jalankan

Perlu Python 3.9+ dan API key Twelve Data dengan akses XAU/USD serta interval 5 menit (ketersediaan, biaya, dan keterlambatan data tergantung paket).

```bash
cd /Users/triyogadibrata/Workspace/Personal/Playground/xauusd-signal-m5
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Untuk menyinkronkan 5.000 candle histori ke SQLite dan melihat laporan evaluasi pola langsung dari terminal tanpa membuka browser:

```bash
.venv/bin/python history.py
```

## Penyimpanan Histori & Evaluasi Pola

- Setiap pengambilan data otomatis disimpan dan digabungkan (tanpa duplikasi) ke `data/history.db` pada tabel `candles_m5` beserta waktu UTC.
- Sinyal yang muncul dicatat pada tabel `signal_logs`.
- Aplikasi mengevaluasi 10 variasi pola dari seluruh histori tersimpan (Candlestick + EMA, Variasi Indikator, dan Filter Sesi Waktu UTC), mengurutkannya berdasarkan **Win Rate (%)** dan **Total R**, lalu secara default (`Mode Pola: Otomatis`) menggunakan pola dengan winrate historis tertinggi untuk sinyal **Open Posisi**.

## Keterbatasan Backtest

Backtest ilustratif mengambil entry di close sinyal, hanya satu posisi aktif per pola pada satu waktu, dan mengasumsikan SL lebih dulu jika SL dan TP tersentuh dalam candle yang sama. Posisi belum selesai tidak dihitung. Tidak ada biaya, spread, slippage, gap atau keterlambatan eksekusi; hasil historis tidak menjamin kinerja masa depan.
