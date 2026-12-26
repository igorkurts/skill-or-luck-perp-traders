%%
# 3. What if skill is extremely rare?

*Optional. It follows from Part 4 of `02_experiment.ipynb`.*

The paper on Taiwan concluded that fewer than 1% of day traders could be expected to profit reliably after costs. That number raises a question about my own results. If skill is that rare, could an experiment like mine see it at all? And if it could, would that help anyone find the skilled people?

This splits into three questions:

1. Can the test detect that skill exists somewhere in the population?
2. Can a ranking find the individuals who have it?
3. Of the people at the top of the ranking, how many are skilled and how many are lucky?

Real data can't answer them, because nobody knows who is really skilled. So here every trader is made up, and I know the truth about each one.
%% code
import pandas as pd
from IPython.display import Image

import rare_skill

results = rare_skill.load()   # precomputed: python3 rare_skill.py takes under a minute
%%
## The made-up market

Some of it is **measured** from the real data and rounded:

- the typical account loses {{-R.MEAN_BP}} basis points per dollar traded after fees, and trades on {{R.STUDY_DAYS}} days in the period;
- its result per dollar, which decides whether it won, behaves as if it swung {{R.NOISE_BP}} basis points a day;
- the plain average of its daily returns, which decides its place in the ranking, is noisier, at {{R.RANKING_NOISE_BP}} basis points a day, because a small wild day counts as much as a large calm one.

My first version used one noise level for both and made the ranking look much better than it is. I found that in a review and corrected it.

The rest I **assumed**, and did not adjust afterwards:

- a trader is either skilled or not, and skill is the same in both periods;
- a **moderate** edge is worth {{R.EDGES['moderate']}} basis points a day more than the others, enough to earn 12 where they lose 12;
- a **strong** edge is worth {{R.EDGES['strong']}}, which leaves 38 after fees, close to what Taiwan's 500 best made in the following year;
- as in the experiment, 10,000 accounts are ranked and {{n(R.COMPARED)}} are compared in the second period. Here the ones who leave do so at random.

Both edges are generous. Over a year of 250 trading days, the extra profit of the moderate one would be about {{f(R.yearly_signal_to_noise(R.EDGES['moderate']),0)}} times the size of a typical random swing, measured against the other traders. After costs it is half that. If finding people like that is hard, finding more ordinary talent is harder.

The share of skilled traders goes from 0% to 25%. Everything else stays fixed, and each combination runs {{n(R.REPS)}} times.
%%
## Rarer skill, same experiment
%% code | alt: Two panels against the share of skilled traders. Left: the test rarely detects skill up to 1% of skilled traders and almost always from 5% for a strong edge or 10% for a moderate one. Right: the share of lucky traders in the top 1% is {{pct(q(.01,'moderate').lucky_top_1pct,0)}} for a moderate edge and {{pct(q(.01,'strong').lucky_top_1pct,0)}} for a strong one when 1% are skilled, and falls as skill becomes common.
rare_skill.fig_shares(results, "figures/rare_skill_shares.png")
Image("figures/rare_skill_shares.png", width=820)
%% code
rare_skill.table(results)
%%
**With nobody skilled**, the test fires in {{pct(q(0).detected)}} of the runs. It should be about 0.5%, since I ask for p below 0.01 and count only the runs where winners are ahead.

**With 1% skilled**, it notices in {{pct(q(.01,'moderate').detected,0)}} of the runs with a moderate edge and {{pct(q(.01,'strong').detected,0)}} with a strong one. A hundred skilled people are in the sample, and most of the time the population looks like pure luck.

**With 10% skilled and a moderate edge**, it almost never misses ({{pct(q(.1,'moderate').detected,0)}}). Even so, {{pct(q(.1,'moderate').lucky_top_1pct,0)}} of the hundred best scores belong to people with no skill. The effect in the population is clear, and picking any one person from the top is still more likely to give me luck than skill.

**A strong edge helps, less than one might think.** With 1% skilled, even the ten best scores out of 10,000 are only {{pct(q(.01,'strong')['precision_top_0.1pct'],0)}} skilled. The narrower the top, the higher the share of skill in it, which fits the paper: its largest profits were in its narrowest group.

The simulated percentages have a standard error of at most {{f(100*R_se)}} points.
%%
## Why the top fills up with luck

It is a matter of counting. Take the case with 1% skilled and a moderate edge: 100 skilled traders and 9,900 without skill.

- A skilled trader reaches the top 100 with probability {{pct(q(.01,'moderate').recall_top_1pct)}}. That makes about {{f(100*q(.01,'moderate').recall_top_1pct,0)}} people.
- One without skill reaches it with probability {{pct((100-100*q(.01,'moderate').recall_top_1pct)/9900,2)}}. That is a quarter of the chance, but there are 9,900 of them, so it makes about {{f(100-100*q(.01,'moderate').recall_top_1pct,0)}} people.

The chance that someone in the top 100 is skilled is Bayes' rule with those numbers:

$$P(\text{skilled}\mid\text{top})=\frac{0.01\times {{f(b_in,3)}}}{0.01\times {{f(b_in,3)}}+0.99\times {{f(b_out,4)}}}\approx {{f(q(.01,'moderate').precision_top_1pct,2)}}$$

Skill makes it about {{f(b_in/b_out,0)}} times easier to reach the top, and the skilled are still far outnumbered there. Fama and French (2010) describe the same problem with mutual funds: with enough of them, some will look extraordinary by chance.
%%
## Would a longer record help?
%% code | alt: Two panels against the number of trading days per period, with 1% of traders skilled. For a moderate edge, the share of runs where skill is detected rises from {{pct(q(.01,'moderate').detected,0)}} at 30 days to {{pct(q(.01,'moderate',240).detected,0)}} at 240, and the share of lucky traders in the top 1% falls from {{pct(q(.01,'moderate').lucky_top_1pct,0)}} to {{pct(q(.01,'moderate',240).lucky_top_1pct,0)}}.
rare_skill.fig_days(results, "figures/rare_skill_days.png")
Image("figures/rare_skill_days.png", width=820)
%%
It helps a lot with the first question and less with the second. With 1% skilled and a moderate edge, going from 30 trading days per period to 240 takes detection from {{pct(q(.01,'moderate').detected,0)}} to {{pct(q(.01,'moderate',240).detected,0)}}, and the lucky share of the top 1% from {{pct(q(.01,'moderate').lucky_top_1pct,0)}} to {{pct(q(.01,'moderate',240).lucky_top_1pct,0)}}. Even with 240 days, most of the top 1% is luck. The typical active account in my real sample had about 30.
%%
## What this can and cannot say

It can say what an experiment of this size would miss. It cannot say how many skilled traders there are on Hyperliquid, or whether there are any.

There is a trap in reading it backwards. The real test did fire, and in this clean market it fires mostly when skill is common. But Part 4 of the second notebook showed that unequal fees, risk and activity also make it fire, in {{pct(sl.detected)}} of the runs, with nobody skilled. So the real result is not evidence that skill is common.

The made-up traders are also simpler than people. Their days are independent and follow a normal curve, and their skill never fades. I tried days with more extreme results, and the top of the ranking came out slightly more skilled. In the real data, winners stayed more often than losers, and here leaving is random.

What I take from it is a caution about both answers. A test can be right about a population and of little use for choosing a person. It can also find nothing while a hundred skilled people are in the sample.

## Sources

- Fama, E. F. and French, K. R. (2010). Luck versus skill in the cross-section of mutual fund returns. *The Journal of Finance*, 65(5), 1915-1947. https://doi.org/10.1111/j.1540-6261.2010.01598.x
- Barber, B. M., Lee, Y.-T., Liu, Y.-J. and Odean, T. (2014). The cross-section of speculator skill: Evidence from day trading. *Journal of Financial Markets*, 18, 1-24. https://doi.org/10.1016/j.finmar.2013.05.006
