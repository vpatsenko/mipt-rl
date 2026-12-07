"""Download BTCUSDT 1h spot klines from Binance Public Data, clean them, write data/btcusdt_1h.csv + data/config.json.

Usage: python download.py
"""
import hashlib, io, json, urllib.request, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "btcusdt_1h.csv"
CONFIG = ROOT / "data" / "config.json"

PAIR, INTERVAL = "BTCUSDT", "1h"
START, END = pd.Timestamp("2024-11-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")  # [START, END), 24 months
URL = "https://data.binance.vision/data/spot/monthly/klines/{p}/{i}/{p}-{i}-{m}.zip"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
SPLIT = (0.6, 0.2, 0.2)


def fetch(url, path):
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return path.read_bytes()


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in pd.period_range(START.tz_localize(None), END.tz_localize(None) - pd.Timedelta(hours=1), freq="M"):
        url = URL.format(p=PAIR, i=INTERVAL, m=m.strftime("%Y-%m"))
        blob = fetch(url, RAW / url.rsplit("/", 1)[1])
        expected = fetch(url + ".CHECKSUM", RAW / (url.rsplit("/", 1)[1] + ".CHECKSUM")).split()[0].decode()
        assert hashlib.sha256(blob).hexdigest() == expected, f"checksum mismatch: {url}"
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
        frames.append(df[pd.to_numeric(df.open_time, errors="coerce").notna()])  # drop a header row if present
    return pd.concat(frames, ignore_index=True)


def to_time(t):
    # Binance spot archives switched from milliseconds to microseconds on 2025-01-01: detect per row.
    t = t.astype("int64")
    us = t >= 10**15
    return pd.to_datetime(np.where(us, t // 1000, t), unit="ms", utc=True), np.where(us, 10**6, 10**3)


def clean(raw):
    df = raw.copy()
    for c in COLS[:7]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    stats = {"raw_rows": len(df)}
    df = df.dropna(subset=["open_time", "close_time"])
    df["time"], per_sec = to_time(df.open_time)
    # completed candle: close_time = open_time + 1h - 1 tick (compared in the file's own unit)
    complete = (df.close_time.astype("int64") - df.open_time.astype("int64")) == 3600 * per_sec - 1
    stats["incomplete_or_bad_close_time"] = int((~complete).sum())
    df = df[complete]
    in_range = (df.time >= START) & (df.time < END) & (df.time == df.time.dt.floor("h"))
    stats["outside_period_or_not_on_hour"] = int((~in_range).sum())
    df = df[in_range].sort_values("time", kind="stable")
    dup = df.time.duplicated(keep="first")
    stats["duplicate_timestamps_removed"] = int(dup.sum())
    df = df[~dup]
    v = df[["open", "high", "low", "close", "volume"]]
    ok = (np.isfinite(v).all(axis=1) & (v[["open", "high", "low", "close"]] > 0).all(axis=1) & (v.volume >= 0)
          & (df.low <= np.minimum(df.open, df.close)) & (np.maximum(df.open, df.close) <= df.high))
    stats["invalid_rows_removed"] = int((~ok).sum())
    df = df[ok][["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    full = pd.date_range(START, END, freq="h", inclusive="left")
    missing = full.difference(df.time)
    stats["clean_rows"] = len(df)
    stats["missing_hours"] = len(missing)
    stats["missing_hours_list"] = [str(t) for t in missing[:200]]
    return df, stats


def split_bounds():
    hours = int((END - START) / pd.Timedelta(hours=1))
    b1 = START + pd.Timedelta(hours=round(SPLIT[0] * hours))
    b2 = START + pd.Timedelta(hours=round((SPLIT[0] + SPLIT[1]) * hours))
    return {"train": [str(START), str(b1)], "validation": [str(b1), str(b2)], "test": [str(b2), str(END)],
            "convention": "half-open [start, end) on candle open time, UTC", "total_hours": hours}


def main():
    df, stats = clean(download())
    df.assign(time=df.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(OUT, index=False, float_format="%.8f")
    cfg = {
        "source": "Binance Public Data (https://data.binance.vision/)",
        "exchange": "Binance", "market": "spot", "pair": "BTC/USDT", "symbol": PAIR, "candle_interval": INTERVAL,
        "period": [str(START), str(END)],
        "download": {"url_template": URL, "files": "monthly klines, one zip per month, SHA-256 verified against .CHECKSUM",
                     "timestamp_units": "open_time/close_time in ms before 2025-01-01 and in us from 2025-01-01 "
                                        "(Binance spot archive change); detected per row (>=1e15 -> us)"},
        "cleaning_rules": [
            "keep completed candles only: close_time == open_time + 1h - 1 tick",
            "keep candles with open time in [period start, period end) and exactly on the hour (UTC)",
            "sort by open time; drop duplicate timestamps keeping the first record",
            "drop rows with non-finite values, non-positive prices, negative volume, or low <= min(open, close) <= max(open, close) <= high violated",
            "missing hours are NOT filled; data is divided into contiguous segments downstream",
        ],
        "cleaning_stats": stats,
        "splits": split_bounds(),
        "prepared_file": OUT.name,
        "prepared_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
    }
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "missing_hours_list"}, indent=2))
    print(json.dumps(cfg["splits"], indent=2))


if __name__ == "__main__":
    main()
