"""How 224,544 active accounts became a sample of 10,000. Reads data/selection.csv; the record is in SAMPLE_SELECTION.md."""
import matplotlib.pyplot as plt
import pandas as pd

from style import BLUE, GREY, INK, SOFT, TALL, title


def load(path="data/selection.csv"):
    return check(pd.read_csv(path))


def check(steps):
    """Every step must be no larger than the one before, and what is kept plus what is left out must add up to the step before."""
    kept = steps[steps.kind == "kept"].set_index("step").accounts
    out = steps[steps.kind == "excluded"].groupby("step").accounts.sum()
    assert steps.kind.isin(["kept", "excluded", "outcome"]).all() and (steps.accounts > 0).all()
    assert kept.index.is_unique and kept.is_monotonic_decreasing
    assert (kept.shift().sub(kept).dropna() == out).all(), "the exclusions do not add up"
    assert (steps.accounts[steps.kind == "outcome"] <= kept.iloc[-1]).all()
    return steps


def fig_selection(steps, path):
    """Bars for what was kept at each step, with what was left out written beside them, and the follow-up outcome set apart."""
    check(steps)
    kept, after = steps[steps.kind == "kept"].reset_index(drop=True), steps[steps.kind == "outcome"].iloc[0]
    short = {"Fewer than 10 days of day trading": "with fewer than 10 days of day trading", "More than 200 trades on an average day": "above 200 trades on an average day",
             "Already examined or already used": "already examined or already used", "Missing from my list of accounts": "missing from my list", "Not drawn": "not drawn"}
    fig, ax = plt.subplots(figsize=TALL)
    last, low = len(kept) - 1, len(kept) + 0.45
    ax.barh(kept.index, kept.accounts, color=[GREY] * last + [BLUE], height=0.62)
    ax.barh(low, after.accounts, color="white", edgecolor=BLUE, linewidth=1.4, height=0.62)
    pad = kept.accounts.max() * 0.012
    for y, row in kept.iterrows():
        gone = steps[(steps.kind == "excluded") & (steps.step == row.step)]
        ax.text(row.accounts + pad, y - (0.17 if len(gone) else 0), f"{row.accounts:,}", va="center", color=INK, fontweight="bold")
        if len(gone):
            ax.text(row.accounts + pad, y + 0.19, "left out: " + "; ".join(f"{n:,} {short[c]}" for n, c in zip(gone.accounts, gone.category)), va="center", color=SOFT, fontsize=10)
    ax.text(after.accounts + pad, low - 0.17, f"{after.accounts:,}", va="center", color=INK, fontweight="bold")
    ax.text(after.accounts + pad, low + 0.19, "a follow-up outcome, not a selection step", va="center", color=SOFT, fontsize=10)
    ax.axhline(last + 0.72, color=GREY, lw=0.8)
    ax.set_yticks([*kept.index, low], [*kept.category, after.category])
    ax.set_ylim(low + 0.5, -0.5)
    ax.set_xlim(0, kept.accounts.max() * 1.14)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[["bottom", "left"]].set_visible(False)
    n = dict(zip(kept.step, kept.accounts))
    title(fig, f"I drew {n[last + 1]:,} accounts at random from the {n[last]:,} that were eligible", "Number of accounts left after each step. Only the last step, the draw, is random.")
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    fig_selection(load(), "figures/selection.png")
