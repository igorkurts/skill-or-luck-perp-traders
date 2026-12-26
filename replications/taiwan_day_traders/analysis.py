"""Did the day traders who won in the first period win again in the second? Reads data/, writes results.md and three charts. Run: python3 analysis.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import BLUE, GREY, INK, OCHRE, SOFT, TALL, WIDE, title

TAIWAN = (.066 / .200, .129 / .800)   # paper, Table 3, panel A: winners who won again, losers who won. The division is mine; the paper prints the four cells


def repeat_rates(won_1, won_2, draws=10_000, seed=7):
    """Share of first-period winners and losers who won in the second period, with a p-value from shuffling the winner label."""
    won_1, won_2 = np.asarray(won_1, bool), np.asarray(won_2, bool)
    n1, n0, k = won_1.sum(), (~won_1).sum(), won_2.sum()
    a, b = won_2[won_1].mean(), won_2[~won_1].mean()
    hits = np.random.default_rng(seed).hypergeometric(k, n1 + n0 - k, n1, draws)
    p = (1 + (np.abs(hits / n1 - (k - hits) / n0) >= abs(a - b) - 1e-12).sum()) / (draws + 1)
    se = (a * (1 - a) / n1 + b * (1 - b) / n0) ** .5
    return dict(winners=a, losers=b, everyone=won_2.mean(), diff=a - b, low=a - b - 1.96 * se, high=a - b + 1.96 * se, p=p, n_winners=int(n1), n_losers=int(n0))


def from_counts(row, **k):
    """repeat_rates from one row of data/other_measures.csv."""
    n1, n0 = row.winners_1, row.accounts - row.winners_1
    return repeat_rates(np.r_[np.ones(n1), np.zeros(n0)], np.r_[np.arange(n1) < row.won_both, np.arange(n0) < row.losers_who_won_2], **k)


def same_day_only(path="data/round_trips_only.csv"):
    """The biased measure on the same accounts, from its counts."""
    c = pd.read_csv(path); c = c.loc[c.index.repeat(c.accounts)]
    return repeat_rates(c.first_period == "won", c.second_period == "won")


def groups(d, draws=2000, seed=7):
    """Mean second-period return of each first-period group (1 = lowest score, 10 = highest), each account with the same weight."""
    rng = np.random.default_rng(seed); out = []
    for g, z in d.dropna(subset=["return_2_bp"]).groupby("group_1"):
        x = z.return_2_bp.to_numpy(float); m = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        out.append((int(g), len(x), x.mean(), *np.percentile(m, [2.5, 97.5])))
    return pd.DataFrame(out, columns=["group", "accounts", "mean_bp", "low", "high"])


def fig_repeat(rows, path, heading, note):
    """Pairs of bars. rows: (name, share of winners who won again, share of losers who won)."""
    f, ax = plt.subplots(figsize=(9, 1.5 + 1.05 * len(rows))); h = .36
    for i, (name, w, l) in enumerate(rows):
        for v, y, c, t in ((w, i - h / 2, BLUE, "won before"), (l, i + h / 2, GREY, "lost before")):
            ax.barh(y, v * 100, h * .94, color=c); ax.text(v * 100 + .8, y, f"{v:.0%}" + (f" of those who {t}" if i == 0 else ""), va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(length=0); ax.spines[["bottom", "left"]].set_visible(False)
    title(f, heading, note); f.savefig(path); plt.close(f)


def fig_groups(g, path):
    f, ax = plt.subplots(figsize=TALL); ax.axhline(0, color=INK, lw=1)
    ax.vlines(g.group, g.low, g.high, color=BLUE, lw=2); ax.plot(g.group, g.mean_bp, "o", color=BLUE, ms=8)
    for x in g[g.group.isin([1, 7, 10])].itertuples(): ax.text(x.group + .13, x.mean_bp, f"{x.mean_bp:.1f}".replace("-", "\u2212"), va="center")
    ax.set_xticks(range(1, 11), ["1\nlowest score", *map(str, range(2, 10)), "10\nhighest score"]); ax.set_xlabel("Group, by first-period score"); ax.set_ylabel("Basis points per dollar traded")
    ax.set_ylim(min(-22, g.low.min() - 1), 3); ax.text(.72, .4, "break-even", color=SOFT)
    title(f, "Every group lost money afterwards, the best one included", "Mean second-period return after fees, with 95% intervals. Each account has the same weight."); f.savefig(path); plt.close(f)


def figures(r, t, own, taiwan_costs, g):
    fig_repeat([("All trades, open\nones at the close", r["winners"], r["losers"]), ("Only what closed\nthe same day", t["winners"], t["losers"])], "figures/repeat.png",
               "How profit is counted decides how skilled the accounts look", "The same 3,557 accounts. Share who made money in the second period, after fees")
    fig_repeat([("Taiwan", *TAIWAN), ("Hyperliquid,\nown fees", own["winners"], own["losers"]), ("Hyperliquid,\nTaiwan's costs", taiwan_costs["winners"], taiwan_costs["losers"])], "figures/taiwan.png",
               "At Taiwan's costs, the losers look alike and the winners do not", "Share who made money in the next period, after costs. One day of day trading or more in both periods")
    fig_groups(g, "figures/groups.png")


def main():
    d = pd.read_csv("data/accounts.csv"); a = d[d.active_2 == 1]; r = repeat_rates(a.won_1, a.won_2); g = groups(a); t = same_day_only(); o = pd.read_csv("data/other_measures.csv")
    quit_w, quit_l = (1 - d.groupby("won_1").active_2.mean())[[1, 0]]
    L = ["# Results", "", "Made by `analysis.py` from the files in `data/`. The follow-up analyses are in `followups.py` and the simulations in `simulate.py` and `rare_skill.py`.", "",
         f"- Accounts drawn: {len(d):,}. Still active (10 or more day-trading days) in the second period: {len(a):,}.", f"- Made money in the first period: {d.won_1.mean():.1%} of all accounts drawn.",
         f"- Fewer than 10 day-trading days in the second period: {quit_w:.1%} of the winners, {quit_l:.1%} of the losers.", "",
         "| Measure | Winners who won again | Losers who won | Everyone | Difference (95% interval) | p |", "|---|---|---|---|---|---|"]
    for n, x in (("All trades, open ones valued at the daily close", r), ("Only what was bought and sold on the same day (biased)", t)):
        L.append(f"| {n} | {x['winners']:.1%} | {x['losers']:.1%} | {x['everyone']:.1%} | {x['diff'] * 100:.1f} points ({x['low'] * 100:.1f} to {x['high'] * 100:.1f}) | {x['p']:.4f} |")
    L += ["", "Other measures, added after the main result:", "", "| Measure | Who counts | Accounts | Winners who won again | Losers who won | p |", "|---|---|---|---|---|---|"]
    for z in o.itertuples(): x = from_counts(z); L.append(f"| {z.measure} | {z.entry_rule} | {z.accounts:,} | {x['winners']:.1%} | {x['losers']:.1%} | {x['p']:.4f} |")
    L += [f"| Taiwan, worked out from the paper's Table 3, panel A | 1 day or more in both years | all | {TAIWAN[0]:.1%} | {TAIWAN[1]:.1%} | below 0.01 |", "", "The smallest p-value 10,000 shuffles can give is 0.0001.", "",
          "| First-period group | Accounts | Mean return in the second period, bp | 95% interval |", "|---|---|---|---|"] + [f"| {x.group} | {x.accounts} | {x.mean_bp:.1f} | {x.low:.1f} to {x.high:.1f} |" for x in g.itertuples()]
    w = pd.read_csv("data/like_with_like.csv")
    L += ["", "The gap between winners and losers when only similar accounts are compared (bands made with the first period, added after the main result):", "", "| Profit | Compared within bands of | Bands | Accounts | Gap, points | 95% interval | p |", "|---|---|---|---|---|---|---|"]
    L += [f"| {z.profit} | {z.compared_within} | {z.bands} | {z.accounts_used:,} | {z.gap * 100:.1f} | {z.low * 100:.1f} to {z.high * 100:.1f} | {z.p:.4f} |" for z in w.itertuples()]
    open("results.md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); figures(r, t, from_counts(o.iloc[0]), from_counts(o.iloc[1]), g)


if __name__ == "__main__": main()
