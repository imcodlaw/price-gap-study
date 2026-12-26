"""Small cases that can be checked by hand."""
import numpy as np

import gap


def test_zscore_leaves_the_current_minute_out():
    price = np.array([1.0, 2.0, 3.0, 10.0])
    z = gap.zscore(price, 2)                             # yardstick for the last minute: 1, 2, 3 -> mean 2, std 1
    assert np.isnan(z[:3]).all() and z[3] == 8


def test_first_signal_per_session_and_enough_time_left():
    g = np.zeros(3 * gap.SESSION)
    g[[100, 200]] = 3.5, 5                               # session 1: only the first counts
    g[gap.SESSION + 470] = -4                            # session 2: 9 minutes left, too late
    g[2 * gap.SESSION + 464] = -3                        # session 3: exactly 15 minutes left
    assert gap.find_signals(g).tolist() == [100, 2 * gap.SESSION + 464]


def test_outcome_stops_at_the_session_close():
    price = np.full(3 * gap.SESSION, 100.0)
    price[401] = 100                                     # entry, one minute after the signal at 400
    price[450], price[460] = 103, 98                     # +3% and -2% inside the session
    price[gap.SESSION] = 101                             # the close
    price[gap.SESSION + 1:] = 500                        # later: must not matter
    move, to_close = gap.until_close(price, np.array([400]))
    assert np.allclose(move, 300) and np.allclose(to_close, 100)


def test_nothing_from_the_future_leaks_into_a_signal():
    rng = np.random.default_rng(0)
    btc, coin = (100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 6 * gap.SESSION))) for _ in range(2))
    g = gap.zscore(btc, 60) - gap.zscore(coin, 60)
    i = gap.find_signals(g)
    cut = i[2]
    changed = coin.copy()
    changed[cut + 1:] *= 2                               # rewrite everything after the third signal
    again = gap.zscore(btc, 60) - gap.zscore(changed, 60)
    assert np.array_equal(g[: cut + 1], again[: cut + 1], equal_nan=True)
    assert gap.find_signals(again)[:3].tolist() == i[:3].tolist()


def test_twins_are_other_days_at_the_same_time_with_the_closest_volatility():
    length, i = 200 * gap.DAY, np.array([100 * gap.DAY + 77])
    hour, week = np.full(length, 5.0), np.full(length, 5.0)
    hour[i] = 1.0
    calm = [40, 70, 99, 101, 160]
    hour[np.array(calm) * gap.DAY + 77] = 1.1            # five days nearly as calm as the signal
    hour[30 * gap.DAY + 77] = 1.0                        # a perfect match, but 70 days away
    twins, found = gap.find_twins(i, hour, week, length)
    assert found.all() and sorted((twins[0] // gap.DAY).tolist()) == calm and (twins % gap.DAY == 77).all()
