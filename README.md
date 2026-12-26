# When a coin drifts away from Bitcoin, what happens next?

Large coins mostly move with Bitcoin. When one suddenly does not, does that tell us how much the price will move, or which way?

| Question | Answer (26 large Binance perpetuals, 2021-2026, 101,295 signals) |
|---|---|
| **How much?** | **Yes.** If the coin was already stretched over the past week or month, the move until the session closes is 15-23% bigger than in equally volatile ordinary moments, in all three periods |
| **Which way?** | **No.** Betting that the gap closes, that it widens, or that the coin follows Bitcoin: none makes money in every period |
| **Tradable?** | **Not by itself.** It is an alarm that says when to expect wider swings, not a reason to buy or sell |

![The more stretched the week, the bigger the move](figures/dose.png)

Read [price_gap.ipynb](price_gap.ipynb). It also shows a bet that looked significant in 2021-22 (t = 2.4) and then lost money in both later periods.

## How the comparison works
- Each signal is compared with five **twins**: the same coin at the same minute of the day, on other days when the past hour and week were about equally volatile.
- Uncertainty is measured by resampling whole **days**, because coins move together.
- The effect was found in 2023-26 data and then checked on 2021-22, including coins that later collapsed (LUNA, FTT).

## Files
| File | What it does |
|---|---|
| `price_gap.ipynb` | The study: charts, tables, conclusions, limits |
| `gap.py` | The gap, the signals, the twins and what happened until the session closed |
| `test_gap.py` | Small cases that can be checked by hand, including one for look-ahead |
| `download.py` | Gets the public Binance data |
| `results/` | Small tables, so the notebook runs without the download |

## Run it
```bash
pip install -r requirements.txt
pytest
jupyter notebook price_gap.ipynb    # works straight away from results/

python download.py                  # optional: rebuild everything, about 400 MB
python gap.py                       # about a minute
```
