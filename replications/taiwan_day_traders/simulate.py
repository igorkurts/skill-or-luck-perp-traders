"""Three made-up markets that show why the measure matters. Nobody in the first two has any skill. Run: python3 simulate.py"""
import numpy as np
import pandas as pd

from analysis import repeat_rates

NAMES = {"luck": "Pure luck", "holds losers": "No skill, holds losers", "skill": "Real differences"}
MEASURES = ("all trades, open ones at the close", "only what closed the same day")


def market(kind, n=3000, days=30, seed=1):
    """Each account trades on `days` days in each of two periods. A trade earns a during the day and b between the exit time and the close (basis points), and pays a fee of 5.
    luck:         whether a trade is closed on the same day is random.
    holds losers: each account, to its own degree, closes winning trades and leaves losing ones open.
    skill:        each account has its own true average."""
    rng = np.random.default_rng(seed); size = (2, n, days)
    edge = rng.normal(0, 8, (1, n, 1)) if kind == "skill" else 0.
    a, b = rng.normal(edge, 50, size), rng.normal(0, 50, size)
    habit = rng.random((1, n, 1)) if kind == "holds losers" else 0.
    closed = rng.random(size) < np.where(a > 0, .7 + .25 * habit, .7 - .6 * habit)
    everything = np.where(closed, a, a + b) - 5; round_trips = np.where(closed, a - 5, 0)
    return everything.sum(2) > 0, round_trips.sum(2) > 0


def table(runs=20):
    """Average win rates over the runs, and how many runs show winners repeating with p below 0.01."""
    rows = []
    for kind, name in NAMES.items():
        results = [[repeat_rates(*w, draws=2000) for w in market(kind, seed=s)] for s in range(runs)]
        for j, measure in enumerate(MEASURES):
            r = [x[j] for x in results]
            rows.append((name, measure, f"{np.mean([x['winners'] for x in r]):.0%}", f"{np.mean([x['losers'] for x in r]):.0%}", f"{sum(x['p'] < .01 and x['diff'] > 0 for x in r)} of {runs}"))
    return pd.DataFrame(rows, columns=["market", "profit counts", "winners repeat", "losers win", "detects positive persistence"]).set_index("market")


if __name__ == "__main__":
    print(table().to_string())
