%%
# 2. Do winning day traders win again?

I followed 10,000 randomly drawn day traders on Hyperliquid, a crypto futures exchange, through two periods of 158 days, and asked whether the winners of the first were more likely to win the second. The question comes from Barber, Lee, Liu and Odean (2014), who studied Taiwan.

Four results came out of it.

1. **Winners did repeat.** I looked at accounts that kept trading. Of those that made money in the first period, {{pct(main['winners'],0)}} made money again. Of those that lost, only {{pct(main['losers'],0)}} went on to make money.
2. **The best still lost.** The top tenth of the first period lost money on average in the second, after fees.
3. **My first result was far stronger, and it was wrong.** Counted the way I did it then, these same accounts give {{pct(biased['winners'],0)}} against {{pct(biased['losers'],0)}}. Most of that gap comes from the definition of profit.
4. **The match with Taiwan is close and partial.** About 33% of winners won again there, in stocks between 1992 and 2006, and 35% here. Part of that is a coincidence of costs: charge my accounts what trading cost in Taiwan and the figure drops to {{pct(costs['winners'],0)}}.

It would be easy to read the first line as "some traders are skilled". By the end of this notebook I no longer think it shows that, and Part 4 explains why.

How the sample was built is in `01_cleaning.ipynb`.
%% code
import numpy as np
import pandas as pd
from IPython.display import Image

import analysis, followups, rare_skill, simulate

data = pd.read_csv("data/accounts.csv")
active = data[data.active_2 == 1]
print(f"{len(data):,} accounts drawn, {len(active):,} still active in the second period")
%%
## Part 1. Do winners repeat?

An account **won** if it made money over a whole period, after fees. The first period runs from 18 November 2025 to 24 April 2026, the second from 25 April to 29 September 2026. The comparison uses the {{n(len(active))}} accounts with 10 or more days of day trading in both.
%% code
main = analysis.repeat_rates(active.won_1, active.won_2)
pd.crosstab(active.won_1.map({1: "won first", 0: "lost first"}), active.won_2.map({1: "won second", 0: "lost second"}), margins=True, margins_name="all").rename_axis(index=None, columns=None)
%% code
print(f"winners who won again: {main['winners']:.1%}")
print(f"losers who then won:   {main['losers']:.1%}")
print(f"gap:                   {main['diff'] * 100:.1f} points, 95% interval {main['low'] * 100:.1f} to {main['high'] * 100:.1f}")
%%
A gap of 10 points looks large, but with a few thousand accounts some gap will appear even if the past means nothing. How large could that be?

I can find out by breaking the link on purpose. Every account keeps its second-period result. What I shuffle is the label "won first", which I hand out again at random to the same number of accounts. In the shuffled world the past cannot say anything about the future, because the label is random. I do that 10,000 times and measure the gap each time.
%% code | alt: Histogram of the gap in 10,000 shuffles, centred on zero and never beyond 6.5 points. The real gap, 10 points, stands far to the right.
null = followups.null_test(active.won_1, active.won_2)
followups.fig_null(null, "figures/null.png")
Image("figures/null.png", width=820)
%%
No shuffle came close. I still don't report a p-value of zero, because 10,000 shuffles can only tell me that the chance is small. Counting the real result as one of the possible orderings gives $p=(1+0)/(1+10{,}000)$, about 0.0001.

Fisher's exact test answers the same question without shuffling, using the hypergeometric distribution of the table's cells. It agrees.
%% code
print(f"shuffles: p = {null['p']:.4f}")
print(f"exact:    p = {null['fisher_two_sided']:.1e} (two-sided)")
%%
So the two periods are not independent. That is all the test says. It doesn't say why. Accounts can differ in lasting ways that have nothing to do with skill, such as the fees they pay, how much risk they take or how often they trade. I come back to this in Part 4.

It is also worth noticing what the winners' number means. After winning once, an account still lost about two times in three. Relative results can persist while most accounts keep losing.
%%
## Part 2. Would picking the best have worked?

If winners repeat, the obvious next idea is to follow the best ones. For that I need a ranking, and total profit is a poor one: a single lucky day can put anyone at the top. The paper uses a score that rewards consistency, and I use the same idea with my own daily return:

$$S_i=\frac{\bar{r}_i}{s_i}$$

Here $\bar{r}_i$ is the average of the account's daily returns in the first period and $s_i$ is their standard deviation. Two accounts can both earn 5 basis points a day on average (one basis point is 0.01%). If one of them swings by 20 and the other by 200, the first has given me much better evidence that its average is not an accident, and its score is ten times higher.

I sorted the 10,000 accounts by this score and cut the line into ten groups of 1,000. Group 1 has the lowest scores and group 10 the highest. Nothing from the second period enters here.
%% code | alt: Histogram of the first-period score of 10,000 accounts, cut into ten groups of 1,000. Group 1 is on the left, with scores below -0.39, and group 10 on the right, above 0.19.
followups.fig_how_groups(pd.read_csv("data/score_bins.csv"), pd.read_csv("data/score_cuts.csv"), "figures/how_groups.png")
Image("figures/how_groups.png", width=820)
%%
Most scores are below zero. After fees, the average day of a typical account was a loss.

Then I looked at what each group did in the second period. Each account's return is limited to 100 basis points either way, so that a few extreme accounts don't decide the averages.
%% code | alt: Mean second-period return of the ten groups. All are below zero. It goes from -16.5 basis points for group 1 to -9.5 for group 10, and group 7 is slightly higher, at -8.8.
groups = analysis.groups(active)
analysis.fig_groups(groups, "figures/groups.png")
Image("figures/groups.png", width=820)
%%
The ranking did carry some information. Groups with higher scores tended to lose less, and the gap between group 10 and group 1 is {{f(gc['group 10 minus group 1'].estimate)}} basis points (95% interval {{f(gc['group 10 minus group 1'].welch_low)}} to {{f(gc['group 10 minus group 1'].welch_high)}}). But the average account in the best group still lost {{f(-g10)}} basis points per dollar traded.

**Why did group 7 do better than group 10?** This is the odd thing in the chart. Group 7 lost {{f(-g7)}} basis points and group 10 lost {{f(-g10)}}. If the ranking worked perfectly, that should not happen.

The bars give the answer. Each group has a few hundred active accounts with very different results, so its average moves by several points from luck alone. Measured on the unrounded returns, the difference between the two groups is {{f(gc['group 7 minus group 10'].estimate)}} basis points, with an interval from {{f(gc['group 7 minus group 10'].welch_low)}} to {{f(gc['group 7 minus group 10'].welch_high)}}. The data can't tell them apart. And since I only looked at group 7 because it stood out, even a clearer difference would deserve suspicion.
%%
### What about the very best?

The paper's most striking group is much smaller than mine. Its 500 best traders, out of about 450,000 people who day traded in an average year, went on to earn 0.38% a day after costs in the following year. That is the group's market-adjusted return on the value it traded. Five hundred is about 0.1% of everyone. My top group is 10%.

If only a handful of people are good, a tenth of the sample would bury them under lucky ones. So I narrowed the top step by step. This is exploratory. I decided to look after seeing the main result, so I report every cut and don't choose a favourite.
%% code | alt: Share that won and mean return in the second period for the top 10%, 5%, 1% and 0.5% of the ranking, next to random draws of the same size. Narrower tops do somewhat better on average, and the intervals become very wide. The mean interval of every top narrower than 10% includes zero. The top 0.1% is not shown because fewer than five accounts stayed active.
tops = pd.read_csv("data/top_shares.csv")
followups.fig_top_shares(tops, "figures/top_shares.png")
Image("figures/top_shares.png", width=820)
%% code
followups.top_table(tops)
%%
The narrower tops did a little better, as one would expect if a few people were good. The top 5% won more often than random draws of the same size. But each cut leaves fewer accounts, and the uncertainty grows faster than the result. In the top 0.5% there were {{n(top05.active)}} active accounts, and their average could be anywhere from {{f(top05.mean_low)}} to {{f(top05.mean_high)}}.

The slice comparable to Taiwan's would be the top 0.1%, which is ten accounts here. Fewer than five stayed active, too few to conclude anything and too few to publish without exposing someone.

So I can't say that Hyperliquid has no group like Taiwan's 500. I can say that a sample of 10,000 is too small to find one.
%%
## Part 3. The mistake I made first

The first time I ran this experiment, on another sample, winners repeated far more often. I had counted, for each day, only what was bought and sold on that same day. Here is that measure on the accounts used above.
%% code | alt: With all trades counted, 35% of winners and 25% of losers made money. Counting only trades closed the same day, 65% and 18%.
biased = analysis.same_day_only()
analysis.fig_repeat([("All trades, open\nones at the close", main["winners"], main["losers"]), ("Only what closed\nthe same day", biased["winners"], biased["losers"])],
                    "figures/repeat.png", "How profit is counted decides how skilled the accounts look", "The same 3,557 accounts. Share who made money in the second period, after fees")
Image("figures/repeat.png", width=820)
%% code
print(f"winners who won again: {biased['winners']:.1%}")
print(f"losers who then won:   {biased['losers']:.1%}")
%%
A gap of {{f(biased['diff']*100,0)}} points would look like strong evidence of skill. It would also be far more than the paper found in Taiwan, so before believing it I went looking for what could be broken.

The answer was in the paper, which warns about exactly this. Many people sell what has gone up and hold on to what has gone down, hoping it will come back. Shefrin and Statman (1985) called it the **disposition effect**, and Odean (1998) found it in 10,000 accounts at an American broker.

Now think about what my measure did with such a person. The winning trades were closed on the same day, so I counted them. The losing ones stayed open, so I never saw them. The record looked wonderful. If the habit lasts, it looks wonderful again in the next period. That is the likely explanation, although I did not measure the habit directly.
%%
### Checking the ruler

To be sure, I tested both measures where I know the truth, on traders I made up. There are three markets:

1. **Pure luck.** Nobody has skill, and whether a trade is closed the same day is random.
2. **No skill, but people hold losers.** Nobody has skill either. Each account, to its own degree, closes winning trades and leaves losing ones open.
3. **Real differences.** Each account has its own true average, some above and some below the rest.

A good measure should stay quiet in the first two and react in the third. Each market runs 20 times. The last column counts the runs where winners repeat with p below 0.01.
%% code
simulate.table(runs=20)
%%
The second market is the one that matters. Nobody in it has any skill, and the same-day measure detected positive persistence in all 20 runs. With open trades valued at the close, it was detected in none. When the skill is real, both measures see it.

A large sample and a tiny p-value did not protect me from this. The test was fine and the profit figures were wrong.
%%
## Part 4. Can winners repeat without skill?

That mistake is a good reason to look harder at the corrected result too. The shuffle test assumes that, if the past means nothing, all accounts are interchangeable. Real accounts are not. So I built another made-up market and asked how far those differences go.

In this one nobody has skill. The average account loses about what the real ones lost. Then I let accounts differ in ways that last: what they pay, how much their results swing from day to day (I call this noise), and how many days they trade. The size of each difference is estimated from the real data and rounded.
%% code | alt: Share of winners and losers who win again in four made-up markets without skill. {{'Everyone alike: %s and %s. Unequal costs: %s and %s. Unequal noise: %s and %s. All three differences: %s and %s.' % tuple(pct(v) for m in ('equal','unequal costs','unequal noise','study-like') for v in none(m))}} The real accounts: 35.0% and 25.0%.
simulated = rare_skill.load()
rare_skill.fig_no_skill(simulated, "figures/rare_skill_no_skill.png")
Image("figures/rare_skill_no_skill.png", width=820)
%%
With costs, noise and activity all unequal, a market with no skill at all gives {{pct(sl.winners_repeat,0)}} against {{pct(sl.losers_win,0)}}. The real accounts gave {{pct(main['winners'],0)}} against {{pct(main['losers'],0)}}.

The average account loses, so finishing above zero takes luck, and accounts with bigger swings or fewer days get there more often. They do so in both periods. They look like winners who repeat, and they have no edge.

The simulation shows that such differences could produce a gap of this size. It does not show that they did. The result depends on how unequal I make the accounts: as I make them less or more unequal, the gap goes from {{f(sens.gap.iloc[1:6].min()*100,0)}} to {{f(sens.gap.iloc[1:6].max()*100,0)}} points.

So I went back to the real accounts. I split them into bands, meaning groups with similar values in the first period, and compared winners only with losers in the same band.
%% code
followups.like_table(pd.read_csv("data/like_with_like.csv"))
%%
Roughly half of the gap goes away, from {{f(lw('after fees','nothing').gap*100)}} points to about {{f(lw('after fees','daily noise x days traded x fees paid','5 x 4 x 5').gap*100,0)}}. The data allow anything from a third to three quarters. Fees do most of the work: alone they take the gap to {{f(lw('after fees','fees paid','10').gap*100)}} points, against {{f(lw('after fees','daily noise','10').gap*100)}} for noise and {{f(lw('after fees','days traded','10').gap*100)}} for days. Noise was what mattered most in my made-up market, and it matters less here, so the simulation is a warning and not a description of these accounts.

The remaining 5 points are not zero. They could be skill. They could also be some other lasting difference that I did not measure, or did not measure well. Even the part explained by fees is not clean, since paying less, for example by placing patient orders, may itself be a kind of skill. I added this check after seeing the main result, so I treat it as a clue.

There is a natural next question. Suppose real skill does exist but is very rare. Would this experiment notice, and could anyone find the skilled people? That took enough space to become its own notebook, `03_rare_skill.ipynb`. In short: with 10% of traders skilled and a moderate edge, the test almost always notices ({{pct(rs10.detected,0)}} of the runs), and still {{pct(rs10.lucky_top_1pct,0)}} of the top 1% are just lucky. With 1% skilled it hardly ever notices.
%%
## Part 5. Side by side with Taiwan

| | Taiwan (the paper) | Hyperliquid (here) |
|---|---|---|
| Market | stocks | crypto futures, with leverage, open 24 hours |
| Periods | one year against the next, 1992 to 2006 | 158 days against the next 158, once |
| Who | every individual day trader | random accounts, without the fastest bots |
| Profit | the day's trades, open ones at the close | the same idea |
| Cost of buying and selling | about 0.40%, assumed | about 0.08%, what the typical account paid |
| Winner | made money after costs | the same |

The two studies don't count the same people. In the paper, this comparison (Table 3, panel A) includes anyone who day traded at least once in both years. My main result asks for 10 days in both periods, which removes many casual traders. To compare like with like I used a separate random draw of 10,000 accounts, taken with the paper's looser rule. Then I charged them Taiwan's costs.
%% code | alt: Taiwan, 33% of winners and 16% of losers made money the next year. Hyperliquid with its own fees, 35% and 29%. Hyperliquid with Taiwan's costs, 22% and 14%.
other = pd.read_csv("data/other_measures.csv")
own, costs = (analysis.from_counts(other.iloc[i]) for i in (0, 1))
analysis.fig_repeat([("Taiwan", *analysis.TAIWAN), ("Hyperliquid,\nown fees", own["winners"], own["losers"]), ("Hyperliquid,\nTaiwan's costs", costs["winners"], costs["losers"])],
                    "figures/taiwan.png", "At Taiwan's costs, the losers look alike and the winners do not", "Share who made money in the next period, after costs. One day of day trading or more in both periods")
Image("figures/taiwan.png", width=820)
%% code
followups.comparison_table(data, other)
%%
The paper prints the four cells of its table and I did the divisions, so the Taiwan percentages and the ratio are my calculation.

The first column is striking. A winner in Taiwan had a 33% chance of winning again, and a winner here had 35% under either activity rule, in another decade and another kind of market. The last row spoils the match a little. At Taiwan's costs, my winners repeat {{pct(costs['winners'],0)}} of the time.

**What cheap trading does.** Many accounts end close to zero. With low fees, a trader who is slightly bad still finishes above it now and then, and that lifts the losers most: {{pct(own['losers'],0)}} of them won, against 16% in Taiwan. Charge everyone 0.40% and those marginal cases go under. Both percentages fall, and the losers' falls more in proportion. So winners and losers look further apart even though fewer people win. The ratio goes from {{f(cmp.ratio.iloc[2])}} to {{f(cmp.ratio.iloc[3])}}.

A higher ratio is not a sign of more skill. When I charge Taiwan's costs in the made-up market of Part 4, where nobody has any, the ratio also rises, from {{f(sens.ratio.iloc[4])}} to {{f(sens.ratio.iloc[6])}}. I also kept everyone's trades as they were, and people facing a cost of 0.40% would probably trade differently.

**What is left.** At the same cost, last period's winners were {{f(cmp.ratio.iloc[3])}} times as likely to win as last period's losers here, and about {{f(cmp.ratio.iloc[0],0)}} times in Taiwan. Costs can account for most of the difference between the losers. They leave open why Taiwan's winners repeat more.

I can think of several reasons: a year against five months, faster and more automated competitors, information that now reaches everyone at once, positions that leverage forces to close, a market that never closes, or simply the particular months I happened to get. This design can't separate them. Only the first one can be examined at all with my data, and only partly.
%%
## Part 6. Does the length of the period matter?

A year holds more trades than five months, so luck has more time to cancel out. If accounts do differ in some lasting way, longer periods should show it more clearly.

To compare lengths I use one number, the **persistence ratio**:

$$R=\frac{P(\text{win next}\mid\text{won before})}{P(\text{win next}\mid\text{lost before})}$$

If 30% of winners win again and 20% of losers win, $R=30/20=1.5$: past winners are 50% more likely to win than past losers. If the past says nothing, $R=1$. That is the horizontal line in the chart.

I cut the same 316 days into shorter periods and compared each one with the next.
%% code | alt: Persistence ratio for periods of 39, 79 and 158 days. With Taiwan's costs it goes from 1.53 to 1.54 and 1.61. With own fees, from 1.15 to 1.18 and 1.22. All are above 1, and the intervals of the first line overlap.
length = pd.read_csv("data/period_length_intervals.csv")
followups.fig_period_length(length, "figures/period_length.png")
Image("figures/period_length.png", width=820)
%% code
followups.length_table(length, pd.read_csv("data/period_length_differences.csv"))
%%
Winners win more often than losers at every length and under both costs. The two lines sit at different heights for the reason given in Part 5, since higher costs push winners and losers apart, and they lean the same way because they come from the same accounts and the same days. This part uses a larger, weighted sample, so its 158-day ratios differ slightly from Part 5.

Do they really rise? With their own fees, slightly. The 158-day ratio is {{f(ld['own fees'].difference_in_ratio,2)}} above the 39-day one, with an interval of {{f(ld['own fees'].low,2)}} to {{f(ld['own fees'].high,2)}}. With Taiwan's costs the rise is about as large and much less certain, and the interval includes zero.

Two things limit this section. Cutting 316 days into periods of 39 gives seven pairs to compare, 79 days gives three, and 158 days gives one. The longest period, the one I most want to know about, has been observed only once. The intervals account for the same accounts appearing in several pairs, but no calculation can account for months that I never saw. And a longer period also brings other changes: the market turns, and people learn, or quit.

For the same reason I don't extend the line to a full year.
%%
## What could change these conclusions

**Most accounts left.** This is the most serious limit.
%% code | alt: What the 10,000 accounts did in the second period. Of the first-period winners, 41.6% day traded on 10 days or more, 32.8% traded less and 25.6% did not trade. Of the losers, 33.4%, 27.6% and 39.0%.
left = pd.read_csv("data/attrition.csv")
followups.fig_continuation(left, "figures/continuation.png")
Image("figures/continuation.png", width=820)
%%
Only {{n(len(active))}} of the 10,000 accounts met the activity rule again. {{pct(quit_w,0)}} of the winners and {{pct(quit_l,0)}} of the losers fell below it. The main result is about people who carried on, and people who carry on are not a random selection. If the weakest losers quit, the ones who remain are better than losers in general, and the gap I measured is too small. If the weakest winners quit, the same argument makes it too large.

I can check part of this, because many of the accounts that fell below 10 days still traded a little.
%% code
followups.attrition_table(left)
%%
Counting everyone who traded at all, or counting silence as not making money, leaves a gap of 8 to 10 points, so the conclusion does not hang on the 10-day rule.

What nobody can know is how the silent accounts would have done. In the most extreme cases the gap could be anywhere from {{f(att.difference.iloc[3]*100,0)}} to {{f(att.difference.iloc[4]*100,0)}} points. A more useful question is what it would take to erase it. If the silent winners had done as well as the winners who traded, the silent losers would have needed to win {{pct(tip['needed'],0)}} of the time, against {{pct(tip['seen'],0)}} for the losers who traded. That seems unlikely to me, and I can't exclude it.

**Whose results are these?** One person can own several accounts, and some accounts are programs. I removed only the fastest. If one person's five accounts all won twice, I counted five independent winners. All accounts also live through the same market days. The intervals treat them as independent, so the real uncertainty is larger, by an amount I can't measure.

**Which market?** One exchange, 316 days, two periods. Bitcoin fell in the first and rose in the second, so a constant bet on its direction is an unlikely explanation. I can also check it. If an account wins when its average daily return is above zero, winners repeat {{pct(oth(4)['winners'],0)}} of the time and losers win {{pct(oth(4)['losers'],0)}}. Taking out each account's exposure to Bitcoin narrows that to {{pct(oth(5)['winners'],0)}} against {{pct(oth(5)['losers'],0)}}: a smaller gap, still there. Fixed bets on smaller coins are still possible.

**Which profit?** The day ends at midnight UTC because it has to end somewhere, and crypto never closes. Funding payments are not included. Results are per dollar traded, which is not the same as the return on someone's money. Following positions overnight as well gives {{pct(oth(6)['winners'],0)}} against {{pct(oth(6)['losers'],0)}}.

**How blind was I?** Not blind. I had seen the first version's results before I wrote the corrected rule. I froze the rule and drew new accounts, but the dates are the same. Parts 2 and 4 to 6 were added after the main result. A real confirmation needs months that nobody has looked at yet.
%%
## What I learned

A past profit does say something about the next one. In this sample it separates a 25% chance from a 35% chance. That was true while all ten groups lost money on average, so it is no recipe for choosing whom to follow.

How profit is defined mattered more than any statistical choice I made. One reasonable-looking definition turned a common habit into what looked like extraordinary talent.

Persistence can also exist without skill. Differences in fees, risk and activity account for roughly half of the gap in my comparison, with a wide margin of error. If the rest is skill, it may be rare enough that finding the person who has it is much harder than showing that such people exist.

And all of this used public data. The original question depended on an exchange opening its records to a group of researchers. Now anyone can ask it, check my answer, or find the next mistake in it.

What I would like to know next is whether the gap survives several years, a few complete market cycles, and a stretch of future that neither I nor anyone else has seen when the rule is written.

## Sources

- Barber, B. M., Lee, Y.-T., Liu, Y.-J. and Odean, T. (2014). The cross-section of speculator skill: Evidence from day trading. *Journal of Financial Markets*, 18, 1-24. https://doi.org/10.1016/j.finmar.2013.05.006
- Odean, T. (1998). Are investors reluctant to realize their losses? *The Journal of Finance*, 53(5), 1775-1798. https://doi.org/10.1111/0022-1082.00072
- Shefrin, H. and Statman, M. (1985). The disposition to sell winners too early and ride losers too long: Theory and evidence. *The Journal of Finance*, 40(3), 777-790. https://doi.org/10.1111/j.1540-6261.1985.tb05002.x
- Trades: Hydromancer, *Reservoir: Hyperliquid historical market data* (https://hydromancer.xyz/docs/reservoir), CC BY 4.0. The files in `data/` are my own summaries.

This is research, not financial advice.
