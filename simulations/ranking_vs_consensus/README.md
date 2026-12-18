# Can a ranking find the skilled analysts?

A simulation with made-up data. No market data, no real accounts.

**The question.** Analysts make side calls (long or short). We rank them by how often they were right, keep the top 10% and follow them. With the number of calls a typical analyst makes, does the ranking pick out the skilled ones, or mostly the lucky ones? And does following the top 10% beat the consensus, the average of everyone with equal weight?

```bash
pip install numpy matplotlib
python run.py        # about 40 seconds; writes results.md and figures a and b
python ladder.py     # about 2 minutes, 500 worlds per point; writes ladder_results.md and figure c
```

`walkthrough.ipynb` goes through the same simulation one step at a time, with the outputs saved (about 3 minutes to rerun).

## The setup

- 2,000 analysts, 40 assets, 52 weeks. Each asset-week has a return drawn from a normal distribution, in units of its own volatility (σ).
- A share of the analysts is skilled: each of their calls gets the side right with probability *p*. The others are right half the time.
- Each analyst makes 60 calls on random asset-weeks: 30 in the first 26 weeks, used to score, and 30 in the last 26 weeks, used to check.
- Score = share of right calls in the first half. Top = the best 10%.
- In the second half, a group's vote on an asset-week is (longs − shorts) / calls, and its edge is vote × return. Top and consensus are compared on the same asset-weeks, wherever the top group made at least 3 calls.
- The ranking **passes** if top minus consensus is above zero at one-sided p ≤ 0.01 (t test on 26 weekly means).
- The **oracle** follows only the skilled analysts, as if we knew who they were. It is the most there is to gain.
- 2,000 worlds per row.

## Results

| Skilled share | Their hit rate | Ranking passes | Skilled among top 10% | Top edge | Consensus edge | Oracle edge |
|---|---|---|---|---|---|---|
| 0% | 50% | 0.8% | 0% | +0.000 | −0.000 | n/a |
| 10% | 55% | 5.1% | 21% | +0.017 | +0.008 | +0.080 |
| 10% | 60% | 69.2% | 35% | +0.056 | +0.016 | +0.159 |
| 10% | 65% | 100% | 52% | +0.124 | +0.024 | +0.239 |
| 10% | 75% | 100% | 80% | +0.318 | +0.041 | +0.399 |
| 30% | 60% | 99.5% | 74% | +0.117 | +0.048 | +0.159 |

![Skilled share of the top 10% by number of scored calls](fig_a_precision.png)

![Edge of the top 10%, the consensus and the oracle in the same worlds](fig_b_edge.png)

## What this says

1. **With 30 scored calls, the top 10% is mostly luck.** If 10% of analysts are right 60% of the time, only about a third of the top 10% are skilled. To make the top 10% mostly skilled at that hit rate, each analyst needs about 100 scored calls; at 55%, about 300.
2. **The test is calibrated.** When nobody is skilled, the ranking passes in 0.8% of worlds, under the 1% it allows.
3. **In this world, a weak ranking still beats the consensus.** With equal weights, the consensus dilutes the skilled analysts among everyone else. Its edge is about the skilled share times their edge. A top 10% that is only one-third skilled is still about three times richer in skill than the crowd. The ranking wins on average whenever skill exists and lasts. It passes the test in 69% of worlds when the skilled are right 60% of the time, and in nearly all of them from 65% up.
4. **Both leave most of the edge on the table.** At 10% skilled and right 60% of the time, the ranking gets about a third of what the oracle gets, and the consensus about a tenth.

## The ladder: what a real crowd changes

`ladder.py` adds the structure of a real crowd one piece at a time. Each step keeps the ones before:

1. **Uneven calls.** Calls per analyst are heavy-tailed (median 36, 90th percentile about 160). Only analysts with 10 or more scored calls can make the top.
2. **Few blocks.** The error comes from 13 two-week blocks instead of 26 weeks.
3. **Common market.** Assets share a market factor (correlation 0.6), and half of all calls land on 5 assets.
4. **Herding.** Analysts without skill go long 70% of the time. Votes are measured against each group's own average vote.
5. **Fat tails.** Returns follow a t distribution with 3 degrees of freedom, capped at ±4σ.
6. **Delay.** Each call knows its own next 7 days, counted from the day it is made. The weekly vote is checked on the week after, which is when a reader who collects the calls at week's end could act. On average about half of the planted skill falls inside the checked week.

![Share of worlds where the ranking passes, step by step](fig_c_ladder.png)

| Step | 10% skilled, right 60%: passes | top edge | consensus edge |
|---|---|---|---|
| 0. clean | 71% | +0.057 | +0.016 |
| 3. common market | 43% | +0.069 | +0.017 |
| 5. fat tails | 35% | +0.059 | +0.015 |
| 6. delay | 8% | +0.026 | +0.007 |

The full table is in `ladder_results.md`. With no skill, the test passes in 0% to 2% of worlds at every step.

**What the ladder says.**
- **Acting late does the most damage.** Following the calls a week late halves the edge of both groups, and the test passes in 8% of worlds instead of 35%. Even when the skilled are right 65% of the time, it passes in only 34%.
- **Market structure comes next.** Before the delay, the five pieces take the test from 71% to 35%, and the common market factor does the most damage.
- **The ranking still leads.** Its average edge stays three to four times the consensus edge at every step, delay included.

A ranking finds the skilled analysts when you act with them. If you see their calls a week later, you lose about half of the advantage. The structure of the market then hides most of what is left from any test. Neither hands the win to the consensus.

**Why the consensus cannot win here.** When the vote is the share of longs minus shorts, the consensus edge is the average edge of everyone. The top group's edge is the average edge of its members. If any skill carries over from the scoring period to the checking period, the top group holds more of it than the crowd, and its expected edge is higher. The consensus can only come out ahead on average if skill does not carry over at all, or if it is aggregated another way (for example, following the majority side).

## Limits

- In `run.py`, every call is independent. `ladder.py` adds herding, a common market, uneven activity and fat tails, with round numbers chosen to look like a crowd of crypto traders, not fitted to any real data set.
- Skill here is fixed in time. If skill comes and goes, the first-half score says less about the second half, and the ranking loses its advantage.
- Every analyst makes the same number of calls. Real analysts vary a lot, and those with few calls dominate both tails of the ranking.
- The vote is a share of long minus short. A majority-vote rule (follow the side most people take) would treat the consensus differently.
- Score = hit rate. A score that weights by the size of the move, or shrinks toward the average, would rank a bit better.
