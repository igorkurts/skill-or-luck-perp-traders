"""What Bitcoin did in each period, and a small drawing of how a day's profit is measured. Used by 01_cleaning.ipynb. Run: python3 market.py

data/btc_daily.csv has one row per UTC day: the last traded price of BTC on Hyperliquid that day, the same definition as cleaning.daily_close.

How each period is measured
- A daily return belongs to the day it ends on, and goes from one close to the next.
- The second period starts from the close of 24 April, the last price of the first. So the two changes compound to the change of the whole sample.
- The first period starts from the close of 18 November, the first price in the data. The move during that first day is not included.

How the trend is described. The rule is the usual 20% one, written down before it was computed:
- "bull" from the day the close is 20% or more above the lowest close since the last bear state began;
- "bear" from the day the close is 20% or more below the highest close since the last bull state began;
- "undecided" until one of the two happens for the first time, counting from the first day of the data;
- a state starts on the day the rule is met. It is never moved back to the top or the bottom, which are only known later.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cleaning import SECOND_PERIOD
from style import BLUE, GREY, INK, OCHRE, SOFT, WIDE, title

THRESHOLD = 0.20


def load(path="data/btc_daily.csv"):
    """Daily closes as a series indexed by date."""
    return pd.read_csv(path, parse_dates=["date"]).set_index("date").close


def states(btc, threshold=THRESHOLD):
    """Bull, bear or undecided on each day, using only prices up to that day."""
    out, state, low, high = [], "undecided", np.inf, -np.inf
    for price in btc:
        low, high = min(low, price), max(high, price)
        if state != "bull" and price >= low * (1 + threshold):
            state, high = "bull", price
        elif state != "bear" and price <= high * (1 - threshold):
            state, low = "bear", price
        out.append(state)
    return pd.Series(out, index=btc.index)


def summary(btc):
    """One column per period. Changes and falls are fractions; volatility is per year of 365 days."""
    r, state, split = np.log(btc).diff(), states(btc), pd.Timestamp(SECOND_PERIOD)
    out = {}
    for name, inside in (("first period", btc.index < split), ("second period", btc.index >= split)):
        days, x = btc[inside], r[inside].dropna()
        path = btc[(btc.index >= x.index[0] - pd.Timedelta(days=1)) & (btc.index <= days.index[-1])]   # the starting close and every close after it
        out[name] = {
            "days": len(days), "daily returns": len(x), "starting price": path.iloc[0], "last price": path.iloc[-1],
            "change": path.iloc[-1] / path.iloc[0] - 1, "volatility per year": x.std() * 365 ** 0.5,
            "largest fall from a peak": (path / path.cummax() - 1).min(), "share of days up": (x > 0).mean(),
            **{f"days {s}": int((state[inside] == s).sum()) for s in ("bull", "bear", "undecided")},
        }
    return pd.DataFrame(out, dtype=object)


def table(btc):
    """summary() ready to read."""
    pct = lambda v: f"{v:.1%}"; whole = lambda v: f"{v:,.0f}"
    rows = {"change": ("Change in price", pct), "volatility per year": ("Volatility, per year", pct), "largest fall from a peak": ("Largest fall from a peak", pct), "share of days up": ("Days that rose", pct),
            "days bull": ("Days in a bull state", whole), "days bear": ("Days in a bear state", whole), "days undecided": ("Days undecided", whole)}
    s = summary(btc); return pd.DataFrame({c.capitalize(): [f(s[c][k]) for k, (_, f) in rows.items()] for c in s}, index=[name for name, _ in rows.values()])


def fig_market(btc, path="figures/market.png"):
    """BTC over the 316 days, split where the experiment splits it."""
    s, split, up, down = summary(btc), pd.Timestamp(SECOND_PERIOD), btc.max(), btc.min()
    fig, ax = plt.subplots(figsize=WIDE)
    ax.axvspan(split, btc.index[-1], color=BLUE, alpha=0.06, lw=0)
    ax.axvline(split, color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.plot(btc.index, btc / 1000, color=BLUE, lw=1.8)
    ax.set_ylim(down / 1000 - 5, up / 1000 + 17)
    ax.set_xlim(btc.index[0] - pd.Timedelta(days=4), btc.index[-1] + pd.Timedelta(days=24))
    for day, side, dx in ((btc.index[0], "left", 4), (btc.index[-1], "left", 4)):
        ax.plot(day, btc[day] / 1000, "o", color=BLUE, ms=6)
        ax.annotate(f"${btc[day]:,.0f}", (day, btc[day] / 1000), xytext=(dx, 9 if day == btc.index[0] else 0), textcoords="offset points", ha=side, va="bottom" if day == btc.index[0] else "center")
    last = btc[btc.index < split].iloc[-1]
    ax.plot(split - pd.Timedelta(days=1), last / 1000, "o", color=BLUE, ms=6)
    ax.annotate(f"${last:,.0f}", (split, last / 1000), xytext=(-8, 9), textcoords="offset points", ha="right", va="bottom")
    for name, start in zip(s, (btc.index[0], split)):
        ax.text(start + pd.Timedelta(days=4), up / 1000 + 15.5, name.capitalize(), va="top", color=SOFT)
        ax.text(start + pd.Timedelta(days=4), up / 1000 + 10.5, f"{s[name]['change']:+.1%}".replace("-", "\u2212"), va="top", fontsize=15, fontweight="bold")
        ax.text(start + pd.Timedelta(days=42), up / 1000 + 9.7, f"volatility {s[name]['volatility per year']:.0%} a year", va="top", color=SOFT)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("Thousand dollars")
    title(fig, "Bitcoin fell in the first period and rose in the second", "Last traded price of each UTC day, 18 November 2025 to 29 September 2026")
    fig.savefig(path); plt.close(fig)


def fig_profit_example(path="figures/profit_example.png"):
    """The made-up day of 01_cleaning.ipynb: buy 2 at 100, sell 1 at 110, keep 1, close at 90."""
    fig, ax = plt.subplots(figsize=WIDE)
    ax.axvspan(-3, 0, color=GREY, alpha=0.22, lw=0); ax.text(-1.5, 115.5, "day before", ha="center", va="top", color=SOFT)
    for x, label, side, dx in ((0, "day starts", "left", 0.2), (10, "day closes", "right", -0.2)):
        ax.axvline(x, color=SOFT, lw=1, ls=(0, (4, 3))); ax.text(x + dx, 115.5, label, ha=side, va="top", color=SOFT)
    ax.plot([-3, 10], [76, 76], color=SOFT, lw=2, ls=":")
    ax.text(5, 77, "held since the day before:\nits price change is not counted", ha="center", va="bottom", color=SOFT)
    ax.plot([2, 6], [100, 110], color=BLUE, lw=2.5); ax.plot([2, 10], [100, 90], color=OCHRE, lw=2.5)
    for x, y, c in ((2, 100, INK), (6, 110, BLUE), (10, 90, OCHRE)): ax.plot(x, y, "o", color=c, ms=9, zorder=3)
    ax.text(2.2, 101.8, "buy 2 at 100", ha="right", va="bottom"); ax.text(6, 111.8, "sell 1 at 110", ha="center", va="bottom"); ax.text(9.7, 88.2, "keep 1, worth 90", ha="right", va="top")
    for y, name, value, c in ((110, "Realized", "+10", BLUE), (100.5, "Unrealized", "\u221210", OCHRE), (89, "Mark-to-market", "0", INK)):
        ax.text(11, y, name, va="center", color=SOFT if c != INK else INK); ax.text(15.4, y, value, va="center", ha="right", fontsize=16, fontweight="bold", color=c)
    ax.plot([11, 15.4], [94.7, 94.7], color=GREY, lw=1)
    ax.set_xlim(-3, 15.6); ax.set_ylim(73, 117); ax.set_xticks([]); ax.set_yticks([90, 100, 110]); ax.set_ylabel("Price, dollars"); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
    title(fig, "The coin still held cancels the gain on the coin sold", "A made-up day, in dollars, before fees. The coin still held is valued at the closing price.")
    fig.savefig(path); plt.close(fig)


def main():
    btc = load()
    print(summary(btc).map(lambda v: f"{v:,.0f}" if abs(v) >= 1 or v == 0 else f"{v:.1%}").to_string())
    fig_market(btc); fig_profit_example()


if __name__ == "__main__":
    main()
