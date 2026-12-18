"""Can a ranking find the skilled analysts, and does it beat the consensus?

Simulation only: every number comes from made-up worlds. No market data.

World
-----
- N analysts give side calls (long / short) on A assets over W weeks.
- Each asset-week has a return r ~ N(0, 1), in units of its own volatility.
- A fraction f of analysts is skilled: each call gets the side of r right with
  probability p > 0.5. Everyone else is right with probability 0.5.
- Every analyst makes K calls: K/2 in the first half of the weeks (used to
  score) and K/2 in the second half (used to check). Calls land on random
  asset-weeks of that half.

Measures in the second half
---------------------------
- Score = share of right calls in the first half. "Top" = best 10% by score.
- Vote of a group on an asset-week = (longs - shorts) / calls of that group.
- Edge of a group = vote x r, averaged over the asset-weeks where the top
  group made at least 3 calls. Consensus = all analysts, equal weight.
- The ranking "passes" if top minus consensus is above zero with one-sided
  p <= 0.01, using weekly means (t test with W/2 - 1 degrees of freedom).
- Precision = share of the top group that is skilled for real.
- Oracle = the skilled analysts only, as if we knew who they were.

Run: python run.py   (numpy and matplotlib only, under a minute)
"""
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

N, A, W, K = 2000, 40, 52, 60          # analysts, assets, weeks, calls per analyst
TOP = 0.10                             # share of analysts called "top"
WORLDS = 2000                          # worlds per scenario
T_CRIT = 2.485                         # one-sided 1%, t with 25 df (26 test weeks)
SCENARIOS = [                          # (share skilled, hit rate of the skilled)
    (0.00, 0.50),
    (0.10, 0.55),
    (0.10, 0.60),
    (0.10, 0.65),
    (0.10, 0.75),
    (0.30, 0.60),
]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GRAY, AQUA = "#257de0", "#f47230", "#8c8c8c", "#00b894"
INK, INK2 = "#1f1f1f", "#5c5c5c"


def world(rng, f, p):
    """One world. Returns top edge, consensus edge, oracle edge, t, precision."""
    half_w = W // 2
    kh = K // 2
    skilled = rng.random(N) < f
    hit_p = np.where(skilled, p, 0.5)[:, None]
    r = rng.standard_normal((A, W))

    # first half: only the number of right calls matters for the score
    hits = (rng.random((N, kh)) < hit_p).sum(1)
    score = hits + rng.random(N) * 0.5          # random tie break
    top = np.zeros(N, bool)
    top[np.argsort(-score)[: int(TOP * N)]] = True

    # second half: calls on random asset-weeks
    a = rng.integers(0, A, (N, kh))
    w = rng.integers(half_w, W, (N, kh))
    cell = (a * W + w).ravel()
    right = (rng.random((N, kh)) < hit_p).ravel()
    side = np.where(right, 1.0, -1.0) * np.sign(r.ravel()[cell])
    who = np.repeat(np.arange(N), kh)

    def vote(mask):
        s = np.bincount(cell[mask], side[mask], A * W)
        n = np.bincount(cell[mask], minlength=A * W)
        return np.divide(s, n, out=np.zeros_like(s), where=n > 0), n

    v_all, _ = vote(np.ones_like(side, bool))
    v_top, n_top = vote(top[who])
    v_orc, _ = vote(skilled[who]) if skilled.any() else (np.zeros(A * W), None)

    keep = n_top >= 3
    rr = r.ravel()
    e_top, e_all, e_orc = v_top * rr, v_all * rr, v_orc * rr
    diff = (e_top - e_all)[keep]
    week = (np.arange(A * W) % W)[keep]
    wk = np.bincount(week, diff, W)[half_w:] / np.maximum(np.bincount(week, minlength=W)[half_w:], 1)
    t = wk.mean() / (wk.std(ddof=1) / np.sqrt(len(wk)))
    prec = skilled[top].mean()
    return e_top[keep].mean(), e_all[keep].mean(), e_orc[keep].mean(), t, prec


def precision_curve(rng, f, p, ks, worlds=2000):
    """Share of the top 10% that is skilled, by number of scored calls."""
    out = []
    n_sk = int(round(f * N))
    for k in ks:
        sk = rng.binomial(k, p, (worlds, n_sk))
        lu = rng.binomial(k, 0.5, (worlds, N - n_sk))
        s = np.concatenate([sk, lu], 1) + rng.random((worlds, N)) * 0.5
        top = np.argsort(-s, 1)[:, : int(TOP * N)]
        out.append((top < n_sk).mean())
    return np.array(out)


SEED = 20261218
KS = np.array([10, 20, 30, 50, 100, 200, 500, 1000, 2000])


def scenario(j, worlds=WORLDS):
    """All worlds of scenario j. Columns: top edge, consensus edge, oracle edge, t, precision."""
    rng = np.random.default_rng([SEED, j])
    f, p = SCENARIOS[j]
    return np.array([world(rng, f, p) for _ in range(worlds)])


def table(raw):
    lines = ["| Skilled share | Their hit rate | Ranking passes | Skilled among top 10% "
             "| Top edge | Consensus edge | Oracle edge |", "|---|---|---|---|---|---|---|"]
    for (f, p), res in zip(SCENARIOS, raw):
        oracle = f"{res[:, 2].mean():+.3f}" if f > 0 else "n/a"
        lines.append(f"| {f:.0%} | {p:.0%} | {(res[:, 3] >= T_CRIT).mean():.1%} | {res[:, 4].mean():.0%} "
                     f"| {res[:, 0].mean():+.3f} | {res[:, 1].mean():+.3f} | {oracle} |")
    return "\n".join(lines)


def precision_curves(ps=(0.55, 0.60, 0.65), f=0.10):
    rng = np.random.default_rng([SEED, 99])
    return {p: precision_curve(rng, f, p, KS) for p in ps}


def plot_precision(curves):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for (p, y), c in zip(curves.items(), [BLUE, ORANGE, AQUA]):
        ax.plot(KS, y * 100, color=c, lw=2, marker="o", ms=5)
        i = list(KS).index(200)
        ax.annotate(f"right {p:.0%}", (KS[i], y[i] * 100), xytext=(8, -12),
                    textcoords="offset points", ha="left", color=INK, fontsize=8.5)
    ax.axhline(10, color=GRAY, lw=1, ls="--")
    ax.text(1500, 12, "random", color=INK2, fontsize=8.5)
    ax.axvline(K // 2, color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(8, 3000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("scored calls per analyst")
    ax.set_ylabel("skilled in the top 10% (%)")
    style(ax)
    fig.tight_layout()
    return fig


def plot_edges(raw):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    labels = [("none" if f == 0 else f"{f:.0%} at {p:.0%}") for f, p in SCENARIOS]
    for col, c, name, dx in [(0, BLUE, "top 10%", -0.18),
                             (1, ORANGE, "consensus", 0.0),
                             (2, GRAY, "oracle", 0.18)]:
        for i, ((f, p), res) in enumerate(zip(SCENARIOS, raw)):
            if col == 2 and f == 0:
                continue
            v = res[:, col]
            lo, hi = np.percentile(v, [5, 95])
            ax.plot([i + dx, i + dx], [lo, hi], color=c, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(i + dx, v.mean(), "o", color=c, ms=7, mec="white", mew=1.5,
                    label=name if i == 1 else None)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(np.arange(len(SCENARIOS)), labels, fontsize=8.5)
    ax.set_xlabel("skilled share, at hit rate")
    ax.set_ylabel("edge (σ)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    fig.tight_layout()
    return fig


def main():
    matplotlib.use("Agg")
    t0 = time.time()
    raw = [scenario(j) for j in range(len(SCENARIOS))]
    tab = table(raw)
    (OUT / "results.md").write_text(
        f"{WORLDS} worlds per row. N={N}, A={A}, W={W}, K={K} calls per analyst "
        f"({K // 2} scored, {K // 2} checked). Edges in σ of the asset-week return.\n\n" + tab + "\n")
    print(tab)
    for fig, name in [(plot_precision(precision_curves()), "fig_a_precision.png"), (plot_edges(raw), "fig_b_edge.png")]:
        fig.savefig(OUT / name)
        plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    main()
