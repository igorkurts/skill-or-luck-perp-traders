"""What happens to the experiment when only a tiny share of traders has real skill? Every trader here is made up.

ESTIMATED from the study (rounded; see the MEASURED block):
  the typical account lost about 12 basis points (bp) per dollar traded after fees, and the typical account that stayed traded on 30 days.
  An account has two results, and the experiment uses both. Its result per dollar over the whole period decides whether it won; it behaves as if it moved
  120 bp a day. The plain average of its daily returns decides its place in the ranking; that one moves 215 bp a day, because small and wild days count
  as much as large ones. The two are related, with a correlation of about 0.55.
  My first version used a single noise of 110 bp for both, which made the ranking look better than it is. I corrected it after a review, before publishing,
  and left the assumptions below as they were.

ASSUMED (see the ASSUMED block), written before the first run. None of this is an estimate:
  - a trader is either skilled or not, and all skilled traders have the same edge, in both periods.
  - moderate edge: 24 bp a day more than the others, twice the average loss, so a skilled trader makes 12 where the others lose 12.
  - strong edge: 50 bp a day more, which leaves 38 after fees, what the 500 best traders of Taiwan made in the following year.
  - days are independent and normal. Real days have heavier tails (check_days tries them).
  - 10,000 accounts are ranked in the first period. A random 3,557 of them are compared in the second, as in the study. Leaving has nothing to do
    with skill or luck: the simplest choice, and it does not favour either answer. In the study winners stayed a little more often than losers.

MARKETS
  equal          everyone has the same cost, noise and number of days. With no skill, the two periods are unrelated, so the test must stay quiet.
  unequal costs  each account has its own cost, the same in both periods.
  unequal noise  each account has its own daily noise, the same in both periods. Everyone still has the same expected return.
  study-like     both, and each account has its own number of days, the same in both periods.

Three questions, kept apart: can the test see that skill exists (power)? Can I find the skilled traders (precision, recall)? How many at the top are just lucky?

Run: python3 rare_skill.py            writes data/rare_skill.csv, data/rare_skill_sensitivity.csv and figures/rare_skill_*.png
"""
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm

from analysis import repeat_rates
from style import BLUE, GREY, INK, OCHRE, SOFT, WIDE, title

# MEASURED in the study, rounded
ACCOUNTS, COMPARED = 10_000, 3_557
MEAN_BP, STUDY_DAYS = -12, 30                           # return after fees, bp per dollar traded; day-trade days of the typical account that stayed
NOISE_BP, RANKING_NOISE_BP, LINK = 120, 215, 0.55      # daily noise of the result per dollar, of the plain daily return, and the correlation between the two
COST_SPREAD_BP = 5                                     # standard deviation of fees between accounts
NOISE_SPREAD = 0.6                                     # lasting spread of the noise between accounts, in logs (from how it carries over to the second period)
DAYS_PROFILE = ([0, .05, .25, .5, .75, .95, 1], [10, 11, 17, 30, 55, 110, 158])   # share of accounts, day-trade days

# ASSUMED
EDGES = {"moderate": 24, "strong": 50}                 # bp a day above the others
SHARES = [0, .001, .005, .01, .05, .10, .25]
DAYS = [30, 60, 120, 240]                              # days traded in each period
TOPS = {"top_10pct": 1000, "top_1pct": 100, "top_0.1pct": 10}

LEVEL, REPS, SEED = 0.01, 2000, 20140101
MARKETS = ("equal", "unequal costs", "unequal noise", "study-like")
PATH = "data/rare_skill.csv"


def yearly_signal_to_noise(edge, days_a_year=250):
    """Edge over its noise in one year of trading, like a Sharpe ratio measured against the other traders."""
    return edge / NOISE_BP * np.sqrt(days_a_year)


def draw(market, days, rng):
    """One made-up market before skill is added: cost, noise and days of each account, and its luck in each period."""
    z1, z2, c, s, u, e = rng.normal(size=(6, ACCOUNTS))
    order = rng.permutation(ACCOUNTS)                  # who is skilled: the first ones in this order
    n = np.full(ACCOUNTS, days)
    if market == "study-like": n = np.interp(norm.cdf(u), *DAYS_PROFILE).round().astype(int)
    mu = MEAN_BP + COST_SPREAD_BP * c * (market in ("unequal costs", "study-like"))
    wild = np.exp(NOISE_SPREAD * s * (market in ("unequal noise", "study-like"))) / np.sqrt(n)
    daily = mu + RANKING_NOISE_BP * wild * (LINK * z1 + np.sqrt(1 - LINK ** 2) * e)                          # plain average of the daily returns
    sd1 = RANKING_NOISE_BP * wild * np.sqrt(n) * np.sqrt(rng.chisquare(n - 1) / (n - 1))                     # the standard deviation an observer would compute from n normal days
    return mu + NOISE_BP * wild * z1, daily, sd1, mu + NOISE_BP * wild * z2, order


def measure(m1, daily, sd1, m2, order, share, edge):
    """Add the edge to a share of the accounts and run the experiment once."""
    skilled = np.zeros(ACCOUNTS, bool); skilled[order[:round(share * ACCOUNTS)]] = True
    m1, m2 = m1 + edge * skilled, m2 + edge * skilled
    won1, won2 = m1[:COMPARED] > 0, m2[:COMPARED] > 0
    out = [won1.sum(), won2.sum(), (won1 & won2).sum()]
    score = (daily + edge * skilled) / sd1; best = np.argpartition(-score, 1000)[:1000]; best = best[np.argsort(-score[best])]
    for k in TOPS.values(): out += [skilled[best[:k]].sum(), m2[best[:k]].mean()]
    return out


def p_value(n1, k, both, n=COMPARED):
    """Exact version of the shuffle test in analysis.repeat_rates: chance of a gap at least this wide when winner labels are shuffled."""
    away = np.abs(both - n1 * k / n) - 1e-9; middle = n1 * k / n
    return np.minimum(1, hypergeom.sf(np.ceil(middle + away) - 1, n, k, n1) + hypergeom.cdf(np.floor(middle - away), n, k, n1))


def cells(market):
    """(share, edge name, edge) combinations of a market. Variants made only to test the test have no skilled traders."""
    return [(0, "none", 0)] + ([(s, n, e) for n, e in EDGES.items() for s in SHARES[1:]] if market in ("equal", "study-like") else [])


def run(job):
    """All repetitions of one market and length. The same seeds in every cell, so cells differ only in what was changed."""
    market, days, reps = job; todo = cells(market); raw = np.empty((reps, len(todo), 3 + 2 * len(TOPS)))
    for r in range(reps):
        luck = draw(market, days, np.random.default_rng([SEED, r]))
        for i, (share, _, edge) in enumerate(todo): raw[r, i] = measure(*luck, share, edge)
    rows = []
    for i, (share, name, edge) in enumerate(todo):
        n1, k, both, *tops = raw[:, i].T; p = p_value(n1, k, both); w, l = both / n1, (k - both) / (COMPARED - n1)
        x = {"won_1": n1 / COMPARED, "winners_repeat": w, "losers_win": l, "detected": (p < LEVEL) & (w > l), "rejected_either_way": p < LEVEL}
        for (top, size), hit, ret in zip(TOPS.items(), tops[::2], tops[1::2]):
            x[f"precision_{top}"] = hit / size; x[f"lucky_{top}"] = 1 - hit / size
            if share: x[f"recall_{top}"] = hit / round(share * ACCOUNTS)
            x[f"return_2_bp_{top}"] = ret
        row = dict(market=market, days=days if market != "study-like" else STUDY_DAYS, share_skilled=share, edge=name, edge_bp=edge, reps=reps)
        for c, v in x.items(): row[c] = v.mean(); row[c + "_se"] = v.std(ddof=1) / np.sqrt(reps)
        rows.append(row)
    return rows


def simulate(reps=REPS, workers=3):
    jobs = [(m, d, reps) for m in MARKETS for d in (DAYS if m != "study-like" else [STUDY_DAYS])]
    with ProcessPoolExecutor(workers) as pool: return pd.DataFrame([row for rows in pool.map(run, jobs) for row in rows])


def sensitivity(reps=300):
    """How the no-skill, study-like market depends on the spreads between accounts and, in the last row, on costs: Taiwan's are about 32 bp higher."""
    global MEAN_BP, COST_SPREAD_BP, NOISE_SPREAD
    kept, rows = (MEAN_BP, COST_SPREAD_BP, NOISE_SPREAD), []
    for MEAN_BP, COST_SPREAD_BP, NOISE_SPREAD in ((kept[0], 0, 0), (kept[0], 3.5, .4), (kept[0], 5, .4), (kept[0], 5, .5), kept, (kept[0], 5, .75), (kept[0] - 32, *kept[1:])):
        n1, k, both = np.array([measure(*draw("study-like", STUDY_DAYS, np.random.default_rng([SEED, r])), 0, 0)[:3] for r in range(reps)]).T; w, l = both / n1, (k - both) / (COMPARED - n1)
        rows.append(dict(mean_bp=MEAN_BP, cost_spread_bp=COST_SPREAD_BP, noise_spread=NOISE_SPREAD, reps=reps, won_1=(n1 / COMPARED).mean(), winners_repeat=w.mean(), losers_win=l.mean(), ratio=w.mean() / l.mean(), gap=(w - l).mean(), gap_low=np.quantile(w - l, .025), gap_high=np.quantile(w - l, .975)))
    MEAN_BP, COST_SPREAD_BP, NOISE_SPREAD = kept; return pd.DataFrame(rows)


def load(path=PATH):
    """The saved results, one row per market, length, share of skilled traders and edge. Columns ending in _se are Monte Carlo standard errors.
    detected: p < 0.01 and winners ahead. lucky_top_1pct: share of the 100 best scores with no skill. days: per period; 30 is only the typical account in study-like."""
    return pd.read_csv(path)



def table(d, days=STUDY_DAYS):
    """The main columns at one length, for the market where everyone else is alike."""
    d = d[(d.market == "equal") & (d.days == days)]; pct = lambda v, k=0: "" if v != v else f"{v:.{k}%}"
    return pd.DataFrame({"traders with skill": [f"{v:.1%}".replace(".0%", "%") for v in d.share_skilled], "edge": d.edge.to_numpy(), "test detects skill": d.detected.map(lambda v: pct(v, 1)).to_numpy(),
                         "skilled in the top 10%": d.precision_top_10pct.map(pct).to_numpy(), "in the top 1%": d.precision_top_1pct.map(pct).to_numpy(), "in the top 0.1%": d["precision_top_0.1pct"].map(pct).to_numpy(),
                         "skilled people found by the top 1%": d.recall_top_1pct.map(pct).to_numpy(), "return of the top 1%, bp": d.return_2_bp_top_1pct.map(lambda v: f"{v:+.1f}").to_numpy()}).set_index("traders with skill")


def bayes(share, clears_if_skilled, clears_if_not):
    """Chance that an account that clears a bar is skilled."""
    return share * clears_if_skilled / (share * clears_if_skilled + (1 - share) * clears_if_not)


def check_test(cases=40):
    """Largest difference between p_value and the shuffles in analysis.repeat_rates, over simulated markets with and without skill."""
    worst = 0
    for r in range(cases):
        n1, k, both = measure(*draw("equal", 30, np.random.default_rng([SEED + 1, r])), .05 * (r % 2), 24)[:3]
        a, b = np.arange(COMPARED) < n1, np.r_[np.arange(n1) < both, np.arange(COMPARED - n1) < k - both]
        worst = max(worst, abs(repeat_rates(a, b, draws=100_000)["p"] - p_value(n1, k, both)))
    return worst


def check_days(share=.05, edge=24, days=30, reps=300):
    """The same market built day by day: normal days, then heavy-tailed days (Student t, 4 degrees of freedom, same variance)."""
    rows = {}
    for kind in ("shortcut", "normal days", "heavy-tailed days"):
        got = []
        for r in range(reps):
            rng = np.random.default_rng([SEED + 2, r])
            if kind == "shortcut": luck = draw("equal", days, rng)
            else:
                x = rng.normal(size=(3, ACCOUNTS, days)) if kind == "normal days" else rng.standard_t(4, (3, ACCOUNTS, days)) / np.sqrt(2)
                y = MEAN_BP + RANKING_NOISE_BP * (LINK * x[0] + np.sqrt(1 - LINK ** 2) * x[2]); won = MEAN_BP + NOISE_BP * x[:2].mean(2)
                luck = won[0], y.mean(1), y.std(1, ddof=1), won[1], rng.permutation(ACCOUNTS)
            n1, k, both, *tops = measure(*luck, share, edge); p = p_value(n1, k, both)
            got.append([n1 / COMPARED, both / n1, (k - both) / (COMPARED - n1), p < LEVEL and both / n1 > (k - both) / (COMPARED - n1), tops[0] / 1000, tops[2] / 100, tops[4] / 10])
        got = np.array(got, float); rows[kind] = got.mean(0); rows[kind + ", se"] = got.std(0, ddof=1) / np.sqrt(reps)
    return pd.DataFrame(rows, index=["won_1", "winners_repeat", "losers_win", "detected", *(f"precision_{t}" for t in TOPS)]).T


def lines(ax, x, d, column, places):
    """One line per edge, labelled on the line. places: edge -> (position on the x axis, dx, dy, alignment) of its label."""
    for (name, bp), color in zip(EDGES.items(), (OCHRE, BLUE)):
        y = d[(d.edge == name) | (d.edge == "none")][column].to_numpy() * 100; ax.plot(x, y, "o-", color=color, lw=2, ms=6, clip_on=False)
        i, dx, dy, ha = places[name]; ax.annotate(f"{name}\n+{bp} bp a day", (x[i], y[i]), (dx, dy), textcoords="offset points", ha=ha, va="center", color=color)
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)]); ax.set_xticks(x)


def fig_shares(d, path):
    """Rarer skill: the test and the top of the ranking, at the length of the study."""
    d = d[(d.market == "equal") & (d.days == STUDY_DAYS)].sort_values("share_skilled"); x = np.arange(len(SHARES)); f, (a, b) = plt.subplots(1, 2, figsize=WIDE)
    lines(a, x, d, "detected", {"moderate": (4, 10, -8, "left"), "strong": (3, 6, 72, "right")}); lines(b, x, d, "lucky_top_1pct", {"moderate": (4, 8, 10, "left"), "strong": (3, -10, -14, "right")})
    for ax, t in ((a, "Runs where the test finds skill"), (b, "Share of the top 1% with no skill")): ax.set_title(t, loc="left", fontsize=11.5, color=INK); ax.set_xticks(x, [f"{s:.1%}".replace(".0%", "%") for s in SHARES]); ax.set_xlabel("Traders with real skill")
    title(f, "When skill is rare, the test misses it and luck fills most of the top 1%", f"Made-up traders, {STUDY_DAYS} trading days in each period, {REPS:,} runs per point. The horizontal axis is not to scale"); f.savefig(path); plt.close(f)


def fig_days(d, path, share=.01):
    """More days per period, with a fixed share of skilled traders."""
    d = d[(d.market == "equal") & (d.share_skilled == share)].sort_values("days"); x = np.arange(len(DAYS)); f, (a, b) = plt.subplots(1, 2, figsize=WIDE)
    lines(a, x, d, "detected", {"moderate": (2, 10, -10, "left"), "strong": (1, 6, 34, "right")}); lines(b, x, d, "lucky_top_1pct", {"moderate": (2, 6, 14, "left"), "strong": (0, 8, -48, "left")})
    for ax, t in ((a, "Runs where the test finds skill"), (b, "Share of the top 1% with no skill")): ax.set_title(t, loc="left", fontsize=11.5, color=INK); ax.set_xticks(x, DAYS); ax.set_xlabel("Trading days in each period")
    title(f, "A longer record helps with both questions", f"Made-up traders, {share:.0%} of them skilled, {REPS:,} runs per point"); f.savefig(path); plt.close(f)


def fig_no_skill(d, path):
    """Markets where nobody has skill, next to the real accounts."""
    d = d[(d.share_skilled == 0) & (d.days == STUDY_DAYS)].set_index("market").loc[list(MARKETS)]; real = pd.read_csv("data/accounts.csv").query("active_2 == 1"); real = repeat_rates(real.won_1, real.won_2)
    names = {"equal": "Everyone alike", "unequal costs": "Unequal costs", "unequal noise": "Unequal noise", "study-like": "Unequal costs,\nnoise and days"}
    rows = [(names[m], z.winners_repeat, z.losers_win, f"{z.detected:.1%}") for m, z in d.iterrows()] + [("The real accounts", real["winners"], real["losers"], "")]
    f, ax = plt.subplots(figsize=(9, 5.2)); h = .36
    for i, (name, w, l, note) in enumerate(rows):
        for y, v, c, t in ((i - h / 2, w, BLUE, "won before"), (i + h / 2, l, GREY, "lost before")): ax.barh(y, v * 100, h * .94, color=c); ax.text(v * 100 + .5, y, f"{v:.1%}" + (f" of those who {t}" if i == 0 else ""), va="center")
        ax.text(66, i, note, va="center", ha="right")
    ax.text(66, -.62, "runs where the test\nsees winners repeat", va="bottom", ha="right", color=SOFT, fontsize=10.5, linespacing=1.1); ax.axhline(3.5, color=GREY, lw=1); ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 66); ax.set_xticks([]); ax.tick_params(length=0); ax.spines[["bottom", "left"]].set_visible(False)
    title(f, "In a made-up market with no skill, winners can still repeat", "Share who made money in the next period. The first four markets are made up, and nobody in them has skill"); f.savefig(path); plt.close(f)


def figures(d):
    fig_shares(d, "figures/rare_skill_shares.png"); fig_days(d, "figures/rare_skill_days.png"); fig_no_skill(d, "figures/rare_skill_no_skill.png")


if __name__ == "__main__":
    t = time.time(); d = simulate(); d.round(5).to_csv(PATH, index=False); sensitivity().round(5).to_csv("data/rare_skill_sensitivity.csv", index=False); figures(load()); print(f"{len(d)} rows in {time.time() - t:.0f} s")
    print(f"largest gap to the shuffle test: {check_test():.4f}"); print(check_days().round(3).to_string())
