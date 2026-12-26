"""Download 1-minute candles of Binance USDT perpetuals (free public files, no account needed).

    python download.py                 BTC and 26 coins, 2020-12 to last month -> data/{COIN}.parquet  (about 400 MB, resumable by coin)
    python download.py BTC 2024-01     one coin, starting at a given month
"""
import io
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import polars as pl

from gap import COINS_2021, COINS_2023

URL = "https://data.binance.vision/data/futures/um/monthly/klines/{0}USDT/1m/{0}USDT-1m-{1}.zip"
COINS = ["BTC", *sorted(set(COINS_2021 + COINS_2023))]
COLUMNS = ["opentime", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "buy_volume", "buy_quote", "ignore"]
KEEP = ["opentime", "open"]


def months(start):
    year, month = map(int, start.split("-"))
    while (year, month) < (date.today().year, date.today().month):
        yield f"{year}-{month:02d}"
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)


def fetch(job):
    try:
        with urllib.request.urlopen(URL.format(*job), timeout=60) as r:
            blob = zipfile.ZipFile(io.BytesIO(r.read()))
    except urllib.error.HTTPError as e:
        if e.code == 404:                            # the coin was not listed yet
            return None
        raise
    raw = blob.read(blob.namelist()[0])
    t = pl.read_csv(raw, has_header=not raw[:1].isdigit(), new_columns=COLUMNS, infer_schema=False)
    return t.select(pl.col("opentime").cast(pl.Int64), pl.col(KEEP[1:]).cast(pl.Float64))


if __name__ == "__main__":
    coins, start = ([sys.argv[1]] if len(sys.argv) > 1 else COINS), (sys.argv[2] if len(sys.argv) > 2 else "2020-12")
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    for coin in coins:
        if (folder / f"{coin}.parquet").exists():
            continue
        with ThreadPoolExecutor(4) as pool:
            parts = [p for p in pool.map(fetch, [(coin, m) for m in months(start)]) if p is not None]
        table = pl.concat(parts).unique("opentime").sort("opentime")
        table.write_parquet(folder / f"{coin}.parquet")
        print(coin, f"{table.height:,} minutes", flush=True)
