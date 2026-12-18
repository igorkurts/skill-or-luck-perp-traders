"""The ladder: add the structure of a real crowd one piece at a time.

Same question as run.py: does following the top 10% by score beat the
equal-weight consensus? Each step keeps everything from the step before and
adds one thing a real crowd of traders has:

  0. clean           same world as run.py (30 + 30 calls each, 40 independent assets)
  1. uneven calls    calls per analyst are heavy-tailed (median 36, 90th pct ~160);
                     only analysts with 10+ scored calls can make the top
  2. few blocks      the error comes from 13 two-week blocks, not 26 weeks
  3. common market   assets share a market factor (correlation 0.6), and half
                     of all calls land on 5 assets
  4. herding         analysts without skill go long 70% of the time; votes are
                     measured against each group's own average vote
  5. fat tails       returns are t-distributed (3 df), capped at +-4 sigma
  6. delay           each call knows its own next 7 days from the day it is
                     made, but the weekly vote is checked on the week after,
                     the way a reader who sees the calls at week's end would act

Run: python ladder.py   (numpy and matplotlib only, about three minutes)
"""
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from run import BLUE, ORANGE, AQUA, GRAY, INK, INK2, style

N, A, W, TOP = 2000, 40, 52, 0.10
WORLDS = 500
T_CRIT = {25: 2.485, 12: 2.681}        # one-sided 1% critical values of t
STEPS = ["clean", "uneven calls", "few blocks", "common market", "herding", "fat tails", "delay"]
SCENARIOS = [(0.00, 0.50), (0.10, 0.60), (0.10, 0.65), (0.30, 0.60)]
OUT = Path(__file__).resolve().parent

_asset_p_conc = np.r_[np.full(5, 0.5 / 5), np.full(A - 5, 0.5 / (A - 5))]


def world(rng, f, p, step):
    uneven, blocks, market, herd, fat, delay = (step >= k for k in range(1, 7))
    half = W // 2
    skilled = rng.random(N) < f

    # calls per analyst and their placement
    if uneven:
        n = np.clip(np.round(np.exp(rng.normal(np.log(36), 1.16, N))), 1, 2000).astype(int)
        who = np.repeat(np.arange(N), n)
        week = rng.integers(0, W, who.size)
    else:
        who = np.repeat(np.arange(N), 60)
        week = np.concatenate([rng.integers(0, half, (N, 30)), rng.integers(half, W, (N, 30))], 1).ravel()
    asset = rng.choice(A, who.size, p=_asset_p_conc) if market else rng.integers(0, A, who.size)

    # returns: weekly, or daily when the check is delayed
    T = (W + 1) * 7 if delay else W
    if fat:
        e = rng.standard_t(3, (A, T)) / np.sqrt(3.0)
        m = rng.standard_t(3, T) / np.sqrt(3.0)
    else:
        e, m = rng.standard_normal((A, T)), rng.standard_normal(T)
    x = np.sqrt(0.6) * m[None, :] + np.sqrt(0.4) * e if market else e
    cell = asset * W + week
    if delay:
        cs = np.concatenate([np.zeros((A, 1)), np.cumsum(x, 1)], 1)
        wk7 = 7 * np.arange(W + 2)
        weekly = np.clip((cs[:, wk7[1:W + 2]] - cs[:, wk7[:W + 1]]) / np.sqrt(7), -4, 4)
        r = weekly[:, 1:W + 1]              # the vote of week w is checked on week w + 1
        day = 7 * week + rng.integers(0, 7, who.size)
        rc = np.clip((cs[asset, day + 7] - cs[asset, day]) / np.sqrt(7), -4, 4)   # the call's own 7 days
    else:
        r = np.clip(x, -4, 4)
        rc = r.ravel()[cell]

    # sides
    sk = skilled[who]
    right = rng.random(who.size) < np.where(sk, p, 0.5)
    side = np.where(right, 1.0, -1.0) * np.sign(rc)
    if herd:
        side[~sk] = np.where(rng.random((~sk).sum()) < 0.70, 1.0, -1.0)
    hit = side * np.sign(rc) > 0

    # score on the first half
    first = week < half
    n1 = np.bincount(who[first], minlength=N)
    h1 = np.bincount(who[first], hit[first], N)
    elig = n1 >= (10 if uneven else 1)
    score = np.where(elig, h1 / np.maximum(n1, 1), -1.0) + rng.random(N) * 1e-6
    k = max(int(TOP * elig.sum()), 1)
    top = np.zeros(N, bool)
    top[np.argsort(-score)[:k]] = True

    # check on the second half
    sec = ~first
    def vote(mask):
        mm = sec & mask
        s = np.bincount(cell[mm], side[mm], A * W)
        c = np.bincount(cell[mm], minlength=A * W)
        v = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
        if herd:                       # against the group's own habit
            past = first & mask
            v = np.where(c > 0, v - (side[past].mean() if past.any() else 0.0), 0.0)
        return v, c

    v_all, _ = vote(np.ones(who.size, bool))
    v_top, c_top = vote(top[who])
    keep = c_top >= 3
    rr = r.ravel()
    diff = ((v_top - v_all) * rr)[keep]
    wk = (np.arange(A * W) % W)[keep] - half
    unit = wk // 2 if blocks else wk
    nu = (half + 1) // 2 if blocks else half
    s = np.bincount(unit, diff, nu)
    c = np.bincount(unit, minlength=nu)
    um = s[c > 0] / c[c > 0]
    t = um.mean() / (um.std(ddof=1) / np.sqrt(len(um))) if len(um) > 2 else 0.0
    crit = T_CRIT[12] if blocks else T_CRIT[25]
    return t >= crit, skilled[top].mean(), (v_top * rr)[keep].mean(), (v_all * rr)[keep].mean()


SEED = 20261219


def run_step(i, worlds=WORLDS):
    """Mean over worlds, per scenario: passes, precision, top edge, consensus edge."""
    rng = np.random.default_rng([SEED, i])
    return np.array([np.array([world(rng, f, p, i) for _ in range(worlds)], float).mean(0)
                     for f, p in SCENARIOS])


def row(i, res_i):
    cells = [f"{r[0]:.0%} / {r[1]:.0%} / {r[2]:+.3f} vs {r[3]:+.3f}" for r in res_i]
    return f"| {i}. {STEPS[i]} | " + " | ".join(cells) + " |"


def table(res):
    head = "| Step | " + " | ".join(("nobody skilled" if f == 0 else f"{f:.0%} right {p:.0%}") for f, p in SCENARIOS) + " |"
    return "\n".join([head, "|---" * (len(SCENARIOS) + 1) + "|"] + [row(i, r) for i, r in enumerate(res)])


def plot_ladder(res):
    """Pass rate by step, for the steps run so far (res has one entry per step)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    res = np.asarray(res)
    x = np.arange(len(res))
    for j, c in [(1, BLUE), (2, ORANGE), (3, AQUA), (0, GRAY)]:
        f, p = SCENARIOS[j]
        lab = "none skilled" if f == 0 else f"{f:.0%} at {p:.0%}"
        ax.plot(x, res[:, j, 0] * 100, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=lab)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_xticks(np.arange(len(STEPS)), STEPS, fontsize=8.5, rotation=20, ha="right")
    ax.set_xlim(-0.3, len(STEPS) + 0.9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("ranking passes (% of worlds)")
    style(ax)
    fig.tight_layout()
    return fig


def main():
    matplotlib.use("Agg")
    t0 = time.time()
    res = [run_step(i) for i in range(len(STEPS))]
    tab = table(res)
    (OUT / "ladder_results.md").write_text(
        f"{WORLDS} worlds per cell. Each cell: ranking passes / skilled among top 10% / "
        "top edge vs consensus edge (σ).\n\n" + tab + "\n")
    print(tab)
    fig = plot_ladder(res)
    fig.savefig(OUT / "fig_c_ladder.png")
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
