"""Follow-up questions to the main result: chance, groups, narrow tops, who stopped, period length, and the table next to Taiwan.
Reads only data/, prints the tables and writes five charts to figures/. Everything except null_test was added after seeing the main result.
Run: python3 followups.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from style import BLUE, GREY, INK, OCHRE, SOFT, TALL, WIDE, title

TAIWAN = dict(won_1=.200, won_both=.066, only_won_2=.129)   # paper, Table 3, panel A: shares of all day traders, rounded to 0.1 point


# ---------- 1. could chance alone do it? ----------

def null_test(won_1, won_2, shuffles=10_000, seed=7):
    """Shuffle the label "won first" among the accounts and measure the difference each time.
    How many labelled winners win again under a shuffle is a hypergeometric draw, so I draw that number directly.
    p = (1 + b) / (1 + B): b shuffles at least as far from zero as the real difference, out of B.
    fisher_* are the exact versions, with no simulation, from the same hypergeometric distribution."""
    won_1, won_2 = np.asarray(won_1, bool), np.asarray(won_2, bool)
    n1, n0, both, k = won_1.sum(), (~won_1).sum(), (won_1 & won_2).sum(), won_2.sum()
    observed = both / n1 - (k - both) / n0
    hits = np.random.default_rng(seed).hypergeometric(k, n1 + n0 - k, n1, shuffles)
    simulated = hits / n1 - (k - hits) / n0
    b = int((np.abs(simulated) >= abs(observed) - 1e-12).sum())
    table = [[both, n1 - both], [k - both, n0 - k + both]]
    return dict(observed=observed, simulated=simulated, b=b, shuffles=shuffles, p=(1 + b) / (1 + shuffles),
                fisher_two_sided=stats.fisher_exact(table).pvalue, fisher_one_sided=stats.fisher_exact(table, "greater").pvalue)


def fig_null(t, path):
    fig, ax = plt.subplots(figsize=WIDE)
    x, seen = t["simulated"] * 100, t["observed"] * 100
    ax.hist(x, np.arange(-8, 8.01, .5), color=GREY, rwidth=.9)
    top = ax.get_ylim()[1]
    ax.plot([seen, seen], [0, top * .62], color=BLUE, lw=2.5)
    ax.text(seen, top * .66, f"what happened:\n{seen:.1f} points", ha="center", color=BLUE, fontweight="bold")
    ax.text(-11.6, top * .97, f"{t['shuffles']:,} shuffles\n{t['b']} reach {seen:.1f} points either way\np = (1 + {t['b']}) / (1 + {t['shuffles']:,}) = {t['p']:.4f}", va="top", color=INK)
    ax.set_xlim(-12, 12); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Winners' rate minus losers' rate in the second period, percentage points")
    title(fig, "Chance alone never came close to the real gap", f"Differences after shuffling who won first. The furthest shuffle is {np.abs(x).max():.1f} points from zero.")
    fig.savefig(path); plt.close(fig)


# ---------- 2. how the ten groups are made ----------

def fig_how_groups(bins, cuts, path):
    fig, ax = plt.subplots(figsize=WIDE)
    width = bins.score_to - bins.score_from
    ax.bar(bins.score_from, bins.accounts, width * .92, align="edge", color=GREY, zorder=2)
    top = bins.accounts.max() * 1.22
    edges = np.r_[bins.score_from.min(), cuts.score, bins.score_to.max()]
    ax.axvspan(edges[9], edges[10], color=BLUE, alpha=.12, lw=0, zorder=0); ax.axvspan(edges[0], edges[1], color=OCHRE, alpha=.12, lw=0, zorder=0)
    ax.vlines(cuts.score, 0, top, color=INK, lw=.9, zorder=3)
    for i in range(10):
        ax.text((edges[i] + edges[i + 1]) / 2, top * .93, str(i + 1), ha="center", fontweight="bold", color={0: OCHRE, 9: BLUE}.get(i, INK))
    ax.text((edges[0] + edges[1]) / 2, top * .84, "lowest scores", ha="center", color=OCHRE); ax.text((edges[9] + edges[10]) / 2, top * .84, "highest scores", ha="center", color=BLUE)
    ax.set_ylim(0, top); ax.set_xlim(edges[0], edges[10])
    ax.set_xlabel("Score: mean of the account's daily returns divided by their standard deviation, first period")
    ax.set_ylabel("Accounts"); ax.yaxis.set_major_formatter("{x:,.0f}")
    title(fig, "Most accounts scored below zero in the first period", "10,000 accounts, cut into ten groups of 1,000. The lines are the cuts. The first and last bars include everything beyond.")
    fig.savefig(path); plt.close(fig)


# ---------- 4. narrower tops ----------

def fig_top_shares(t, path):
    fig, axes = plt.subplots(1, 2, figsize=TALL, sharey=True, width_ratios=(1, 1))
    y = np.arange(len(t)); ok = t.active.notna().to_numpy()
    for ax, (v, lo, hi, r, k) in zip(axes, (("won_share", "won_low", "won_high", "random_won_share", 100), ("mean_bp", "mean_low", "mean_high", "random_mean_bp", 1))):
        ax.hlines(y[ok] + .17, t[r + "_low"][ok] * k, t[r + "_high"][ok] * k, color=GREY, lw=7); ax.plot(t[r + "_median"][ok] * k, y[ok] + .17, "|", color=SOFT, ms=11, mew=2)
        ax.hlines(y[ok] - .13, t[lo][ok] * k, t[hi][ok] * k, color=BLUE, lw=2); ax.plot(t[v][ok] * k, y[ok] - .13, "o", color=BLUE, ms=8)
        for i in y[ok]: ax.text(t[v][i] * k, i - .24, f"{t[v][i] * k:.0f}%" if k == 100 else f"{t[v][i]:+.1f}", ha="center", va="bottom", color=BLUE, bbox=dict(fc="white", ec="none", pad=1))
    axes[0].set_yticks(y, [f"Top {s.top_percent:g}%\n{s.selected:,.0f} chosen, " + (f"{s.active:.0f} active" if s.active == s.active else "under 5 active") for s in t.itertuples()])
    axes[0].set_ylim(len(t) - .45, -.65); axes[0].set_xlim(0, 75); axes[1].set_xlim(-31, 25)
    for i in y[~ok]: axes[0].text(2, i, "too few accounts to publish", va="center", color=SOFT)
    axes[1].axvline(0, color=INK, lw=1); axes[1].text(.8, len(t) - .6, "break-even", color=SOFT, va="bottom")
    axes[0].set_xlabel("Made money in the second period, %"); axes[1].set_xlabel("Mean second-period return, basis points")
    for ax in axes: ax.tick_params(axis="y", length=0)
    title(fig, "No slice of the top clearly made money after fees", "Blue: ranked by first-period score, 95% interval. Grey: random draws of the same size, middle 95% and median. Exploratory.")
    fig.savefig(path); plt.close(fig)


# ---------- 5. who stopped ----------

def continuation(a):
    """Share of first-period winners and losers with 10 or more day-trading days in the second period, with Wilson intervals."""
    n = a.groupby("first_period").accounts.sum(); k = a[a.second_period == "10 days or more"].set_index("first_period").accounts
    ci = {g: stats.binomtest(int(k[g]), int(n[g])).proportion_ci(.95, "wilson") for g in n.index}
    return pd.DataFrame([(g, n[g], k[g], k[g] / n[g], ci[g].low, ci[g].high) for g in ("won", "lost")], columns=["first_period", "accounts", "continued", "rate", "low", "high"])


def attrition_scenarios(a):
    """The 35% against 25% comparison under different treatments of the accounts that fell below 10 days."""
    c = a.set_index(["first_period", "second_period"]); T, U, N = "10 days or more", "traded, under 10 days", "no trades"; out = []
    n = lambda g, *s: sum(int(c.accounts[g, k]) for k in s); w = lambda g, *s: sum(int(c.won_2[g, k]) for k in s)
    def add(name, w1, n1, w0, n0):
        p, q = w1 / n1, w0 / n0; se = (p * (1 - p) / n1 + q * (1 - q) / n0) ** .5
        out.append((name, w1, n1, w0, n0, p, q, p - q, p - q - 1.96 * se, p - q + 1.96 * se))
    add("Main result: 10 days or more in both periods", w("won", T), n("won", T), w("lost", T), n("lost", T))
    add("Everyone who traded at all in the second period", w("won", T, U), n("won", T, U), w("lost", T, U), n("lost", T, U))
    add("All 10,000, no trades counted as not making money", w("won", T, U), n("won", T, U, N), w("lost", T, U), n("lost", T, U, N))
    add("Extreme: silent winners all lose, silent losers all win", w("won", T, U), n("won", T, U, N), w("lost", T, U) + n("lost", N), n("lost", T, U, N))
    add("Extreme: silent winners all win, silent losers all lose", w("won", T, U) + n("won", N), n("won", T, U, N), w("lost", T, U), n("lost", T, U, N))
    return pd.DataFrame(out, columns="scenario,winners_won,winners,losers_won,losers,winners_rate,losers_rate,difference,low,high".split(","))


def tipping_point(a):
    """Say the winners with no trades would have won as often as the winners who traded. How often would the losers with no trades have to win to close the gap?"""
    s = attrition_scenarios(a).iloc[1]; silent = int(a.accounts[(a.first_period == "lost") & (a.second_period == "no trades")].iloc[0])
    return dict(needed=(s.winners_rate * (s.losers + silent) - s.losers_won) / silent, seen=s.losers_rate)


def fig_continuation(a, path):
    fig, ax = plt.subplots(figsize=WIDE); r = continuation(a).set_index("first_period"); c = a.set_index(["first_period", "second_period"]).accounts
    for y, g in enumerate(("won", "lost")):
        left = 0
        for s, color, ink in (("10 days or more", "#4a5b6c", "white"), ("traded, under 10 days", "#a7b2bd", INK), ("no trades", "#e4e8ec", INK)):
            v = c[g, s] / r.accounts[g] * 100; ax.barh(y, v, .5, left=left, color=color, edgecolor="white")
            ax.text(left + v / 2, y, f"{v:.1f}%", ha="center", va="center", color=ink, fontweight="bold"); left += v
            if y == 0: ax.text(left - v + .3, -.36, "day traded 10 days or more" if s == "10 days or more" else s, color=SOFT)
        ax.text(0.2, y + .36, f"95% interval {r.low[g]:.1%} to {r.high[g]:.1%}", va="center", color=INK, fontsize=10.5)
    ax.set_yticks([0, 1], [f"Won first\n{r.accounts['won']:,} accounts", f"Lost first\n{r.accounts['lost']:,} accounts"]); ax.set_ylim(1.55, -.55); ax.set_xlim(0, 100)
    ax.set_xticks([]); ax.tick_params(length=0); ax.spines[["left", "bottom"]].set_visible(False)
    title(fig, "Most accounts fell below the activity rule, losers more often", "What the 10,000 accounts did in the second period, share of each first-period group.")
    fig.savefig(path); plt.close(fig)


# ---------- 6. length of the periods ----------

def fig_period_length(p, path):
    fig, ax = plt.subplots(figsize=TALL)
    for costs, color, mark, dx in (("Taiwan's costs", BLUE, "o", -1), ("own fees", OCHRE, "s", 1)):
        z = p[p.costs == costs]; x = z.days_per_period + dx
        ax.vlines(x, z.ratio_low, z.ratio_high, color=color, lw=2); ax.plot(x, z.ratio, mark + "-", color=color, lw=1.5, ms=8)
        ax.text(x.iloc[-1] + 4, z.ratio.iloc[-1], costs[0].upper() + costs[1:], va="center", color=color, fontweight="bold")
        for a, b in zip(x, z.ratio): ax.text(a - 2, b + .025, f"{b:.2f}", color=color, ha="right")
    ax.axhline(1, color=INK, lw=1); ax.text(27, 1.012, "1 = winners and losers have the same chance", color=SOFT)
    z = p.drop_duplicates("days_per_period"); ax.set_xticks(z.days_per_period, [f"{d} days\n{k} pair{'s' * (k > 1)}" for d, k in zip(z.days_per_period, z.pairs_of_periods)])
    ax.set_xlim(26, 190); ax.set_ylim(.95, 1.82); ax.set_xlabel("Length of each period, and pairs of neighbouring periods in the data")
    ax.set_ylabel("Winners' rate divided by losers' rate")
    title(fig, "Winning may repeat more over longer periods, but the evidence is thin", "Winners' rate in the next period divided by losers' rate. Bars: 95% intervals from resampling whole accounts.")
    fig.savefig(path); plt.close(fig)


# ---------- 7. next to Taiwan ----------

def comparison(a, other):
    """Four rows with the ratio worked out from counts. Interval of the ratio: normal approximation on its logarithm.
    The paper gives shares rounded to 0.1 point, so Taiwan's range is only what that rounding allows."""
    r = lambda b, w, l: (b / w) / (l / (1 - w)); t = TAIWAN; h = .0005
    lim = [r(t["won_both"] + i * h, t["won_1"] + j * h, t["only_won_2"] + k * h) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    rows = [("Taiwan, 1 day or more in both years", None, t["won_both"] / t["won_1"], t["only_won_2"] / (1 - t["won_1"]), r(t["won_both"], t["won_1"], t["only_won_2"]), min(lim), max(lim), "rounding only")]
    get = lambda m, e: other[(other.measure == m) & other.entry_rule.str.startswith(e)].iloc[0]; o, c = get("Own fees", "1 day"), get("Taiwan's costs", "1 day")
    counts = [("Hyperliquid, main result: own fees, 10 days or more", *(int(v) for v in (a.active_2.sum(), a.won_1[a.active_2 == 1].sum(), a.won_2[a.won_1 == 1].sum(), a.won_2[a.won_1 == 0].sum())))]
    counts += [(n, z.accounts, z.winners_1, z.won_both, z.losers_who_won_2) for n, z in (("Hyperliquid, own fees, 1 day or more", o), ("Hyperliquid, Taiwan's costs, 1 day or more", c))]
    for name, n, n1, b, l in counts:
        p, q = b / n1, l / (n - n1); s = 1.96 * ((1 - p) / b + (1 - q) / l) ** .5; rows.append((name, n, p, q, p / q, p / q * np.exp(-s), p / q * np.exp(s), "95%"))
    return pd.DataFrame(rows, columns="who,accounts,winners_repeat,losers_win,ratio,ratio_low,ratio_high,range".split(","))


# ---------- tables for the notebook ----------

def _pct(v, d=1): return "" if v != v else f"{v:.{d}%}"
def _num(v, d=1): return "" if v != v else f"{v:.{d}f}"


def top_table(t):
    """The narrower tops, ready to read. Cells with fewer than five active accounts stay empty."""
    t = t.set_axis([f"Top {v:g}%" for v in t.top_percent])
    return pd.DataFrame({"chosen": t.selected.map("{:,}".format), "active later": [f"{v:.0f}" if v == v else "under 5" for v in t.active], "won later": t.won_share.map(_pct),
                         "95% interval": [f"{_pct(a)} to {_pct(b)}" if a == a else "" for a, b in zip(t.won_low, t.won_high)], "random draws": t.random_won_share_median.map(_pct),
                         "mean return, bp": t.mean_bp.map(_num), "95% interval ": [f"{_num(a)} to {_num(b)}" if a == a else "" for a, b in zip(t.mean_low, t.mean_high)], "median, bp": t.median_bp.map(_num)})


def like_table(w):
    """The gap when winners are compared only with losers in the same band of first-period noise, days and fees."""
    w = w[((w.profit == "after fees") & (w.compared_within != "daily noise x days traded")) | (w.compared_within == "nothing") | (w.bands.astype(str) == "5 x 4 x 5")]
    name = [("everyone together" if a == "nothing" else a.replace(" x ", ", ") + (f" ({b.replace(' x ', ' × ')})" if "x" in b else "")) for a, b in zip(w.compared_within, w.bands)]
    return pd.DataFrame({"profit": w.profit.to_numpy(), "compared within bands of": name, "accounts": w.accounts_used.map("{:,}".format).to_numpy(), "gap, points": (w.gap * 100).map(_num).to_numpy(),
                         "95% interval": [f"{_num(a * 100)} to {_num(b * 100)}" for a, b in zip(w.low, w.high)], "p": w.p.map(lambda v: _num(v, 4)).to_numpy()}).set_index("profit")


def comparison_table(a, other):
    c = comparison(a, other)
    return pd.DataFrame({"winners who won again": c.winners_repeat.map(_pct), "losers who won": c.losers_win.map(_pct), "ratio": c.ratio.map(lambda v: _num(v, 2)),
                         "95% interval of the ratio": ["not available" if r == "rounding only" else f"{_num(x, 2)} to {_num(y, 2)}" for x, y, r in zip(c.ratio_low, c.ratio_high, c.range)]}).set_index(pd.Index(c.who, name=""))


def length_table(p, d):
    """Persistence ratio by length, and how much the longest differs from the shortest."""
    out = pd.DataFrame({"pairs of periods": p.drop_duplicates("days_per_period").set_index("days_per_period").pairs_of_periods.astype(str)})
    for costs in ("own fees", "Taiwan's costs"): z = p[p.costs == costs].set_index("days_per_period"); out[costs] = [f"{r:.2f} ({a:.2f} to {b:.2f})" for r, a, b in zip(z.ratio, z.ratio_low, z.ratio_high)]
    out.index = [f"{i} days" for i in out.index]; z = d[d.comparison == "158 minus 39 days"].set_index("costs")
    out.loc["158 minus 39 days"] = [""] + [f"{z.difference_in_ratio[c]:+.2f} ({z.low[c]:+.2f} to {z.high[c]:+.2f})" for c in ("own fees", "Taiwan's costs")]; return out


def attrition_table(a):
    s = attrition_scenarios(a).iloc[:3]
    return pd.DataFrame({"winners who won again": s.winners_rate.map(_pct), "losers who won": s.losers_rate.map(_pct), "gap, points": (s.difference * 100).map(_num), "95% interval": [f"{_num(x * 100)} to {_num(y * 100)}" for x, y in zip(s.low, s.high)]}).set_index(pd.Index(s.scenario, name=""))


def main():
    read = lambda name: pd.read_csv(f"data/{name}.csv"); show = lambda name, d: print(f"\n{name}\n{d.to_string(index=False, float_format=lambda v: f'{v:.4g}')}")
    a = read("accounts"); s = a[a.active_2 == 1]; t = null_test(s.won_1, s.won_2)
    print(f"observed {t['observed'] * 100:.2f} points, furthest shuffle {np.abs(t['simulated']).max() * 100:.2f}, b = {t['b']} of {t['shuffles']:,}, p = {t['p']:.6f}; Fisher exact two-sided {t['fisher_two_sided']:.2g}, one-sided {t['fisher_one_sided']:.2g}")
    fig_null(t, "figures/null.png"); fig_how_groups(read("score_bins"), read("score_cuts"), "figures/how_groups.png")
    show("Between groups, second-period return", read("group_contrast")); top = read("top_shares"); show("Tops by first-period score, exploratory", top.iloc[:, :14]); fig_top_shares(top, "figures/top_shares.png")
    q = read("attrition"); show("Continued", continuation(q)); show("If the accounts that stopped were counted", attrition_scenarios(q)); print({k: round(v, 4) for k, v in tipping_point(q).items()}); fig_continuation(q, "figures/continuation.png")
    p = read("period_length_intervals"); show("Period length", p); show("Difference between lengths", read("period_length_differences")); fig_period_length(p, "figures/period_length.png"); show("Next to Taiwan", comparison(a, read("other_measures")))


if __name__ == "__main__": main()
