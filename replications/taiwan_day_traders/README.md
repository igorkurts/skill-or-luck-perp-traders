# Do winning day traders win again?

In 2014 Barber, Lee, Liu and Odean studied every individual day trader on the Taiwan Stock Exchange over 15 years, with records provided by the exchange. Today some exchanges publish every trade, so one of their questions can be asked again with public data: if an account made money day trading in one period, is it more likely to make money in the next?

This is a partial replication with 10,000 randomly drawn accounts from Hyperliquid, a crypto futures exchange.

![Accounts moving from the first period to the second](figures/animation.gif)

## Where to start

| Notebook | What it covers |
|---|---|
| [`02_experiment.ipynb`](02_experiment.ipynb) | The results, my first mistake and the comparison with Taiwan. Start here. |
| [`01_cleaning.ipynb`](01_cleaning.ipynb) | From one raw day of trades to the sample: what counts as profit, what the market was doing, who was studied. |
| [`03_rare_skill.ipynb`](03_rare_skill.ipynb) | Optional. A simulation: if only a few traders are skilled, would a test like this notice, and could they be found? |

Each one also comes as a web page (`.html`) that opens without internet. Download the three into the same folder.

## What came out

1. **Winners repeat, a little.** 35% of the accounts that made money in the first period made money again. Of those that lost, 25% went on to make money. The gap is 10 points (95% interval 6.7 to 13.3).
2. **The best still lost.** The top tenth of the first period lost 9.5 basis points per dollar traded in the second, after fees. The bottom tenth lost 16.5.
3. **My first result was wrong.** Counting only what was bought and sold on the same day gives 65% against 18%. People who close winners and hold on to losers look skilled under that measure, even when they are not.
4. **Repeating is not the same as skill.** In a made-up market where nobody is skilled, lasting differences in fees, risk and activity are enough to give 34% against 25%. Among the real accounts, comparing only similar ones cuts the gap roughly in half, to about 5 points.
5. **Taiwan is close on winners.** There, 33% of winners and 16% of losers won the next year. Here, with the paper's activity rule, it is 35% and 29%, and 22% and 14% once accounts are charged Taiwan's costs.

![Second-period return by first-period group](figures/groups.png)

![Taiwan and Hyperliquid](figures/taiwan.png)

## How it was done

- **Periods:** 18 Nov 2025 to 24 Apr 2026, then 25 Apr to 29 Sep 2026, 158 days each.
- **Who:** accounts with 10 or more days of day trading in the first period and at most 200 trades on an average day. Day trading means buying and selling the same coin on the same UTC day.
- **Left out before the draw:** accounts I had already examined or used in the first version, on purpose. Another 555 accounts were missing from my list by mistake. The counts, the reasons and the effect on the result are in [SAMPLE_SELECTION.md](SAMPLE_SELECTION.md).
- **Profit:** all of the day's trades, with what is still open valued at the daily close, minus fees. Funding payments are not included.
- **Second period:** 3,557 accounts had 10 or more days of day trading again. The main comparison uses these.
- The rule and the code of the main result were frozen before this sample was drawn. Everything else was added afterwards and is labelled that way.

## What to be careful with

- It is not a blind test. I had seen the first version's results when I wrote the corrected rule. The accounts are new and the period is the same.
- It is one market, for less than a year. Bitcoin fell 17% in the first period and rose 8% in the second.
- 58% of the winners and 67% of the losers fell below the activity rule in the second period. Counting everyone who traded at all, the gap is 8 points.
- One person can own several accounts, and some accounts are programs.
- Returns are per dollar traded. They are not returns on the money in the account.

## Files

| File | What it is |
|---|---|
| `text/` | The text and code of the notebooks. `build_notebooks.py` fills in the numbers, runs them and makes the web pages |
| `cleaning.py` | From raw trades to each account's profit |
| `market.py`, `selection.py` | Bitcoin in each period and the drawing of the profit example; how the sample was selected |
| `analysis.py` | The main result. Makes [`results.md`](results.md) |
| `followups.py` | Shuffle test, ten groups, narrower tops, who stopped, period length, comparison with Taiwan |
| `simulate.py`, `rare_skill.py` | Made-up traders: the two measures of profit, and rare skill |
| `animation.py`, `style.py` | The animation and the look of the charts |
| `data/accounts.csv` | One row per account, 10,000 rows |
| other files in `data/` | Counts and summaries used by the charts, computed from account-level records that I don't publish |

Columns of `accounts.csv`: `won_1` made money in the first period; `group_1` 1 is the lowest score and 10 the highest; `active_2` 10 or more day-trading days in the second period; `won_2` made money in the second; `return_2_bp` second-period return in basis points per dollar traded, limited to 100 either way.

`accounts.csv` has no addresses, coins, dates or dollar amounts. Returns are rounded, more where few accounts look alike, so that every row matches at least five eligible accounts. In 18 rows the return is left blank. Because of the rounding, group averages can differ by up to about 1 basis point from the unrounded ones.

```
pip install -r requirements.txt     # pandoc is also needed, for the formulas in the web pages
python3 analysis.py
python3 followups.py
python3 rare_skill.py               # about half a minute
python3 build_notebooks.py          # downloads one raw day, about 180 MB, the first time
```

The raw file has the addresses of everyone who traded that day. The code swaps them for numbers when it loads the file, and `raw/` is never committed.

## Sources

- Barber, B. M., Lee, Y.-T., Liu, Y.-J. and Odean, T. (2014). The cross-section of speculator skill: Evidence from day trading. *Journal of Financial Markets*, 18, 1-24. https://doi.org/10.1016/j.finmar.2013.05.006. The Taiwan percentages are my calculation from Table 3, panel A.
- Hydromancer, *Reservoir: Hyperliquid historical market data*, https://hydromancer.xyz/docs/reservoir, downloaded from [Hugging Face](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/` are summaries I made from it, under the same license. The code is MIT, like the rest of this repository.

This is research, not financial advice.
