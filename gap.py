"""Find moments when a coin drifts away from Bitcoin, and measure what happens until the 8-hour session closes.

    python gap.py        data/{COIN}.parquet -> results/signals.parquet   (about a minute)

z-score   how unusual the current price is, against the coin's own previous hour / day / week / month
gap       z(BTC) - z(coin): positive when the coin lags behind Bitcoin, negative when it has run ahead
signal    the first minute in each session (00-08, 08-16, 16-24 UTC) in which the 1-hour gap reaches 3
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

FOLDER = Path(__file__).parent
SESSION, DAY = 480, 1440                                                     # minutes
WINDOWS = {"1h": 60, "24h": DAY, "7d": 7 * DAY, "30d": 30 * DAY}
TRIGGER, MIN_LEFT = 3, 15
START, END = np.datetime64("2020-12-01"), np.datetime64("2026-12-21")
SPLIT = np.datetime64("2023-01-01")
# Large coins of each time, so that 2021-22 includes later collapses (LUNA, FTT)
COINS_2021 = "ETH BNB XRP ADA DOT LTC LINK BCH DOGE SOL UNI AVAX FIL EOS TRX ETC XLM MATIC LUNA FTT".split()
COINS_2023 = "ETH XRP BNB SOL DOGE TRX ADA LINK AVAX SUI XLM BCH HBAR LTC DOT UNI NEAR AAVE 1000PEPE APT".split()


def load(coin):
    """Price at the start of every minute from START to END; NaN where the coin did not trade."""
    table = pl.read_parquet(FOLDER / "data" / f"{coin}.parquet")
    price = np.full(int((END - START) / np.timedelta64(1, "m")), np.nan)
    minute = table["opentime"].to_numpy() // 60_000 - START.astype("datetime64[m]").astype(int)
    keep = (minute >= 0) & (minute < len(price))
    price[minute[keep]] = table["open"].to_numpy()[keep]
    return price


def rolling(price, function):
    """Apply a polars expression to the listed part of the price only (rolling windows crawl over long empty stretches)."""
    listed = np.flatnonzero(np.isfinite(price))
    out = np.full(len(price), np.nan)
    if len(listed):
        part = slice(listed[0], listed[-1] + 1)
        table = pl.DataFrame({"p": price[part]}).with_columns(pl.col("p").fill_nan(None).forward_fill(60))      # bridge holes of up to an hour
        out[part] = table.select(function(pl.col("p")).fill_null(np.nan)).to_series().to_numpy()
    return out


def zscore(price, window):
    """Distance from the average of the PREVIOUS `window` minutes, in standard deviations. The current minute is not in its own yardstick."""
    return rolling(price, lambda p: (p - p.rolling_mean(window + 1).shift(1)) / p.rolling_std(window + 1).shift(1))


def volatility(price, window):
    return rolling(price, lambda p: p.log().diff().rolling_std(window))


def find_signals(gap):
    """Index of the first minute per session with |gap| >= TRIGGER, if at least MIN_LEFT minutes remain."""
    hit = (np.abs(np.nan_to_num(gap)) >= TRIGGER).reshape(-1, SESSION)
    session = np.flatnonzero(hit.any(axis=1))
    minute = hit[session].argmax(axis=1)
    return (session * SESSION + minute)[SESSION - 1 - minute >= MIN_LEFT]


def until_close(price, i):
    """From one minute after i to the session's close: (largest move either way, move at the close), both in bps."""
    shape = np.shape(i)
    i = np.ravel(i)
    close = (i // SESSION + 1) * SESSION                                     # first minute of the next session
    path = price[: len(price) // SESSION * SESSION].reshape(-1, SESSION)[:, ::-1]
    highest, lowest = (f.accumulate(path, axis=1)[:, ::-1].ravel() for f in (np.fmax, np.fmin))
    entry, last = price[i + 1], price[close]
    up, down = np.fmax(highest[i + 1], last) / entry - 1, 1 - np.fmin(lowest[i + 1], last) / entry
    return (np.maximum(up, down) * 1e4).reshape(shape), ((last / entry - 1) * 1e4).reshape(shape)


def find_twins(i, last_hour, last_week, length, count=5):
    """For each signal: `count` ordinary moments of the same coin, at the same minute of the day, within 60 days, whose volatility was closest."""
    days = np.r_[-60:0, 1:61] * DAY
    twin = i[:, None] + days
    inside = (twin > DAY) & (twin + SESSION < length)
    twin = np.where(inside, twin, DAY + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = sum(np.abs(np.log(v[twin] / v[i][:, None])) for v in (last_hour, last_week))
    distance = np.where(inside & np.isfinite(distance), distance, np.inf)
    best = np.argsort(distance, axis=1)[:, :count]
    found = np.isfinite(np.take_along_axis(distance, best, axis=1)).all(axis=1)
    return np.take_along_axis(twin, best, axis=1), found


def study(coin):
    price = load(coin)
    btc = np.load(FOLDER / "data" / "btc_z.npy", mmap_mode="r")
    z = {w: zscore(price, n) for w, n in WINDOWS.items()}
    gap = {w: btc[k] - z[w] for k, w in enumerate(WINDOWS)}
    i = find_signals(gap["1h"])
    i = i[(i > DAY) & (i + SESSION < len(price))]
    twins, found = find_twins(i, volatility(price, 60), volatility(price, 7 * DAY), len(price))
    side = np.sign(gap["1h"][i])
    move, to_close = until_close(price, i)
    twin_move, twin_close = until_close(price, twins)
    time = START.astype("datetime64[m]") + i
    table = pl.DataFrame({
        "coin": [coin] * len(i), "time": time.astype("datetime64[ms]"), "minutes_left": SESSION - 1 - i % SESSION,
        "side": side.astype(np.int8),                                        # +1 the coin lags Bitcoin, -1 it has run ahead
        "z_btc": btc[0][i], "z_coin": z["1h"][i], "gap_1h": np.abs(gap["1h"][i]),
        **{f"gap_{w}": gap[w][i] * side for w in list(WINDOWS)[1:]},         # positive = same direction as the 1-hour gap
        "move": move, "to_close": to_close, "twin_move": twin_move.mean(axis=1), "twin_to_close": twin_close.mean(axis=1)})
    listed = np.where(time < SPLIT, coin in COINS_2021, coin in COINS_2023)
    return table.filter(pl.Series(found & listed)).filter(pl.col("time") >= pl.datetime(2021, 1, 1))


def example(coin="SOL", since=np.datetime64("2024-01-01")):
    """The first signal of `coin` in 2024 that comes with a stretched week: prices around it, for the notebook's first chart."""
    s = pl.read_parquet(FOLDER / "results" / "signals.parquet").filter(
        (pl.col("coin") == coin) & (pl.col("time") >= since) & (pl.col("gap_7d") > 2)).row(0, named=True)
    i = int((np.datetime64(s["time"]) - START) / np.timedelta64(1, "m"))
    minutes = np.arange(-180, s["minutes_left"] + 2)
    pl.DataFrame({"minute": minutes, "btc": load("BTC")[i + minutes], "coin": load(coin)[i + minutes]}).with_columns(
        pl.lit(coin).alias("name"), pl.lit(s["time"]).alias("signal")).write_parquet(FOLDER / "results" / "example.parquet")


if __name__ == "__main__":
    btc = load("BTC")
    np.save(FOLDER / "data" / "btc_z.npy", np.stack([zscore(btc, n) for n in WINDOWS.values()]))
    with get_context("spawn").Pool(4) as pool:
        tables = pool.map(study, sorted(set(COINS_2021 + COINS_2023)), chunksize=1)
    signals = pl.concat(tables).with_columns(pl.col(pl.Float64).fill_nan(None).cast(pl.Float32)).drop_nulls().sort("time", "coin")
    signals.write_parquet(FOLDER / "results" / "signals.parquet")
    example()
    print(f"{signals.height:,} signals")
