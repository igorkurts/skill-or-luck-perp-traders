# How the sample was selected

This is the record behind `figures/selection.png`. The counts are in `data/selection.csv`, and `selection.py` checks that they add up and draws the figure.

Everything that decides who could be drawn is measured in the first period, 18 November 2025 to 24 April 2026, with one small exception described under "The list I drew from".

## The steps

| Step | Left out | Accounts left |
|---|---|---|
| Active in the first period: day traded at least once | | 224,544 |
| Minimum activity: 10 or more days of day trading | 174,695 | 49,849 |
| Trading frequency limit: at most 200 trades on an average day of day trading | 3,561 | 46,288 |
| Eligible for an independent evaluation | 7,115 | 39,173 |
| Final random sample | 29,173 | 10,000 |

Day trading means buying and selling the same coin on the same UTC day.

The 7,115 accounts left out at the fourth step are:

- **6,302 used in the first version of this experiment.** I wanted to test the corrected measure on accounts it had not seen.
- **258 I had examined in earlier research.** Some of them had come to my attention because they were profitable, so keeping them could have tilted the result. They are 0.6% of the accounts that met the activity and frequency rules.
- **555 missing from the list I drew from.** This was a gap in my data, explained below.

The first two exclusions were deliberate, and I made them before the draw. Only the draw is random: 10,000 of the 39,173 eligible accounts, each with the same chance. The 29,173 that were not drawn could serve in a later test, but they are not untouched. By chance, 2,896 of them are in the separate draw I use for the comparison with Taiwan's Table 3, and 8,929 were in a first version of the period-length analysis, which I later redid without them. Together that is 10,935 accounts. An overall figure in my first version, with the biased measure, also included every account that met its rules. And the code that rounds the published file compares each row with the returns of all eligible accounts. I have not looked at results for the undrawn accounts as a group.

After the draw, 3,557 of the 10,000 accounts day traded on 10 or more days in the second period. That is an outcome I observed later. It played no part in the selection.

## Which accounts the counts cover

I split all accounts into two halves with a fixed rule that does not look at trading, and I keep one half closed for later tests. The counts above cover the open half. Nearly all the accounts I had examined before were placed in the open half on purpose, so the closed half would stay clean. Those that met the activity and frequency rules leave at the fourth step.

## The list I drew from

To be drawn, an account had to be on my list of accounts. I built that list mainly from monthly snapshots of balances, plus the exchange's public leaderboard. A snapshot only shows accounts with a balance on that day.

An account that arrived, traded and emptied its balance between two snapshots could therefore be missed. That is what happened to the 555. For 393 of them (71%), no first-period snapshot falls between their first and last trading days. Among the eligible accounts on the list, that is true of 7%.

All 555 belong to the open half. I checked this with the same rule that made the split.

In the first period they traded for less time and won less often than the accounts on my list:

| First period | Missing from the list | On the list, met the rules and not examined before |
|---|---|---|
| Median days of day trading | 12 | 21 |
| Median days between first and last trade | 18 | 74 |
| Made money after fees | 20.0% | 26.3% |

Had they been on the list, I would have expected about 140 of them in a sample of 10,000. Fewer than five of the 555 were active in the second period, and the main comparison only uses active accounts. So I added four active accounts to the sample, the most there could be, and gave all of them the same result. In the worst case, winners repeat between 34.9% and 35.2% of the time (35.0% as published), and losers win between 24.9% and 25.1% (25.0% as published).

The share of accounts that stopped trading changes a little more. With the 555 counted, it goes from 58.4% to about 58.8% among first-period winners, and from 66.6% to about 67.1% among losers.

I did not draw a new sample. I already knew the results, and replacing the main sample at that point would have been a worse problem than the gap.

There is a second effect. The list also uses snapshots and a leaderboard from after the first period, so an account that kept its balance for longer had more chances to be on it. Of the 10,000 accounts drawn, 374 appear only in those later sources. Without them, 9,626 accounts remain and 3,354 are active: winners repeat 35.8% of the time (366 of 1,021) and losers win 25.2% (588 of 2,333). The conclusion is the same. I ran this check after seeing the main result.
