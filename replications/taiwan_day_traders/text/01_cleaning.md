%%
# 1. From public trades to a fair sample

In 2014 Brad Barber, Yi-Tsung Lee, Yu-Jane Liu and Terrance Odean published a study of every individual who day traded on the Taiwan Stock Exchange between 1992 and 2006. They asked whether anyone was good at it, or whether the winners of each year were only lucky.

What makes it possible to try this again is the data. The exchange provided the authors with complete transaction records, fifteen years of them, with a code for each trader. That is not something an individual can usually get.

Today there is another way in. On some decentralized exchanges every trade is public and tied to an account. Hyperliquid, a crypto futures exchange, is one of them, and anyone can download its trade history. Someone with a computer, some programming and some statistics can now work on questions that used to need an exchange's own records.

So I took one question from the paper: **if an account made money day trading in one period, is it more likely to make money in the next?** This is a partial replication in a very different market, with less than a year of data. It is not a test of the whole paper.

This first notebook covers the data. The second one, `02_experiment.ipynb`, has the results. If you only have five minutes, read that one.
%% code
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image

import cleaning, market, selection
from style import BLUE, GREY, INK, WIDE, title

%matplotlib inline
%%
## One raw day

The trades come from the [Hydromancer Reservoir](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir), which publishes one file per day and market. Each trade appears twice, once for the account that bought and once for the account that sold.

I use 316 days, from 18 November 2025 to 29 September 2026, and all perpetual markets, which are futures with no expiry date. To show the steps I open one of them, 18 July 2026. The file has the addresses of everyone who traded that day, so `load_day` swaps each address for a number before anything else happens.
%% code
fills = cleaning.load_day(cleaning.get_raw("2026-07-18"))
fills.drop(columns="account").dtypes.to_frame("type")
%%
Each row is one trade of one account. `sign` is 1 for a buy and -1 for a sell. `fee` is what the account paid in dollars, negative when the exchange paid the account. `start_position` is what the account held just before the trade.

That last column is useful, because it lets me check the file against itself. The position before each trade has to equal the position after the previous one. If a trade were missing, the chain would break. In the same way, everything bought must equal everything sold.
%% code
cleaning.check_day(fills).to_frame("18 July 2026")
%%
The first three lines describe the file and the rest should be zero. They are, so I had nothing to remove or fill in. Most of the work turned out to be deciding what to measure.
%%
## What counts as profit

Suppose an account buys two coins at 100, sells one at 110, and still holds the other when the day closes at 90. Did it make money?
%% code | alt: A made-up day. Two coins bought at 100. One is sold at 110, a realized gain of 10. The other is worth 90 at the close, an unrealized loss of 10. Together they make zero. A position held since the day before is drawn separately and its price change is not counted.
market.fig_profit_example("figures/profit_example.png")
Image("figures/profit_example.png", width=820)
%%
- **Realized profit** is what the closed trade earned: +10.
- **Unrealized profit** is what the open one would earn if it were sold at the closing price: -10.
- **Mark-to-market profit** adds the two: 0.

My first version of this project counted only the realized part. It is the natural thing to do if you think of a day trade as something opened and closed on the same day, and it was wrong. The second notebook shows how much it changed the answer.

The measure I use now takes everything the account traded that day and values what is left at the close. For account $i$ on day $d$, adding over coins $c$:

$$\text{profit}_{i,d}=\sum_{c}\left[\text{sold}_{c}-\text{bought}_{c}+\left(q^{\text{bought}}_{c}-q^{\text{sold}}_{c}\right)\times \text{close}_{c}\right]-\text{fees}_{i,d}$$

`sold` and `bought` are in dollars, and $q$ is a number of coins. The paper values open trades at the day's close too. Here is the example again, this time through `cleaning.py`, which is a readable version of the calculation I ran on all 316 days. I added a second account that already owned one coin from the day before and sold it at 110.
%% code
example = pd.DataFrame({
    "account": [0, 9, 0, 9, 1, 9, 9, 9],
    "coin": pd.Categorical(["COIN"] * 8),
    "sign": [1, -1, -1, 1, -1, 1, -1, 1],
    "price": [100, 100, 110, 110, 110, 110, 90, 90],
    "size": [2, 2, 1, 1, 1, 1, 0.001, 0.001],
    "fee": [0.0] * 8,
})
day = cleaning.by_coin(example, cleaning.daily_close(example)).set_index("account").loc[[0, 1]]
day.index = ["bought 2, sold 1", "sold 1 held since yesterday"]
day[["bought_usd", "sold_usd", "round_trips_only", "profit"]].rename(columns={"round_trips_only": "realized the same day"})
%%
The first account comes out at zero, as it should.

The second one gets +20, because it sold at 110 something that was worth 90 at the close. The measure asks what today's decisions were worth by the end of today. It never looks at what the coin cost originally, and it ignores the price change of a position that was simply carried over. So the sum of these daily profits is an account's result from its trading, and it can differ from the change in its balance. Funding payments, which holders of futures pay each other every hour, are left out as well.
%%
**Returns.** To compare large and small accounts I divide the profit by half of everything bought and sold that day:

$$r_{i,d}=\frac{\text{profit}_{i,d}}{\tfrac{1}{2}\left(\text{bought}_{i,d}+\text{sold}_{i,d}\right)}$$

For a trade opened and closed the same day, that is close to profit divided by the size of the trade. It says how much was earned per dollar traded. It is not a return on the money in the account: someone who trades ten times their balance and loses 0.1% per dollar traded has lost about 1% of the balance.

Now the real day.
%% code
coins = cleaning.by_coin(fills, cleaning.daily_close(fills))
accounts = cleaning.by_account(coins)
dt = accounts[accounts.day_trade]

print(f"accounts that traded:                {len(accounts):,}")
print(f"day traders among them:              {len(dt) / len(accounts):.0%}")
print(f"day traders who made money:          {(dt.profit > 0).mean():.0%} after fees, {(dt.before_fees > 0).mean():.0%} before")
print(f"everyone's profit before fees, added: {abs(coins.before_fees.sum()) / accounts.volume.sum():.6f} of the volume")
%%
I call an account a day trader on a given day if it bought and sold the same coin on that day, in UTC.

The last line checks the bookkeeping. In futures, whatever one side of a trade gains the other side loses, so before fees the profits of all accounts have to add up to zero.
%% code | alt: Histogram of one day's returns after fees among day traders. The most common result is a small loss, up to 20 basis points.
r = (dt.profit / dt.volume * 1e4).clip(-199.9, 199.9)
edges = np.arange(-200, 201, 10)
fig, ax = plt.subplots(figsize=WIDE)
_, _, bars = ax.hist(r, edges, color=GREY, rwidth=0.9)
for bar, left in zip(bars, edges):
    if left >= 0: bar.set_color(BLUE)
ax.axvline(0, color=INK, lw=1)
ax.set_xlabel("Return after fees, basis points per dollar traded (1 basis point = 0.01%)")
ax.set_ylabel("Day traders")
title(fig, "On 18 July 2026, the most common result was a small loss", "One day, all day traders. Blue: made money. Grey: lost money. The first and last bars include everything beyond.")
%%
## Two periods, and what the market was doing

I cut the 316 days in half. The first half decides who is studied, who counts as a winner and who ranks at the top. The second half is only used to see what happened next.

| | First period | Second period |
|---|---|---|
| Dates | 18 Nov 2025 to 24 Apr 2026 | 25 Apr to 29 Sep 2026 |
| Days | 158 | 158 |

The Taiwan study compares each of fourteen years with the next. Mine compares one pair of periods, so it matters a lot what the market was doing in them.
%% code | alt: Bitcoin's daily price over the 316 days. It fell 16.7% in the first period, with a sharp drop between late January and early February, and rose 8.0% in the second, after a fall in June and a jump in August.
btc = market.load()
market.fig_market(btc, "figures/market.png")
Image("figures/market.png", width=820)
%% code
market.table(btc)
%%
Volatility is how much the daily price swings, scaled to a year. To avoid calling a market "bull" or "bear" by eye I used a common rule: bull once the price closes 20% above its last low, bear once it closes 20% below its last high, and undecided until one of them happens. By that rule the second period was split about evenly, and most of the first was undecided or bear.

Why does this matter? Imagine someone who always bets on prices going up and has no other idea. If both periods rise, that person wins twice and looks skilled. Here Bitcoin fell {{pct(-btc_s['first period']['change'])}} in the first period and rose {{pct(btc_s['second period']['change'])}} in the second, so a constant bet on its direction would not have been helped twice.

This does not rule out other fixed bets. Of the 171 coins with a price on all three dates, 72 fell in both periods, so someone who was always short in those coins, meaning they bet on falling prices, was helped twice. Watching the same people through several reversals would be a much better way to separate a fixed bet from real judgement.
%%
## Keeping the future out of the past

The easiest way to fool myself here would be to let something from the second period decide who gets studied or who counts as a winner. `two_periods` is the function that splits the days, so I tested it. I ran it on made-up accounts, replaced everything after 24 April with noise, and ran it again.
%% code
rng = np.random.default_rng(1)
dates = pd.date_range("2025-11-18", "2026-09-29").strftime("%Y-%m-%d")
days = pd.DataFrame([(a, d) for a in range(300) for d in rng.choice(dates, 60, replace=False)], columns=["account", "date"])
days["volume"], days["day_trade"] = 1000.0, True
days["profit"] = rng.normal(-0.5, 5, len(days))

changed = days.copy()
future = changed.date >= cleaning.SECOND_PERIOD
changed.loc[future, "profit"] = rng.normal(0, 50, future.sum())

before, after = cleaning.two_periods(days), cleaning.two_periods(changed)
print("first-period results identical: ", before[["won_1", "score_1"]].equals(after[["won_1", "score_1"]]))
print("second-period results identical:", before.won_2.equals(after.won_2))
%%
Changing the future moves the second period and leaves the first alone. I repeated the test on the real accounts: the sample, the winners and the ranking stayed the same.
%%
## Who gets studied

I had three conditions, all measured in the first period: enough activity to judge, not a very fast bot, and not an account I already knew something about. The counts below cover a random half of all accounts. The other half is closed, for later tests, and I have not opened it.
%% code | alt: Bars of the accounts left after each step. 224,544 active in the first period, 49,849 with at least 10 days, 46,288 at most 200 trades a day, 39,173 eligible for an independent evaluation, 10,000 drawn at random. Set apart, 3,557 still active in the second period.
steps = selection.load()
selection.fig_selection(steps, "figures/selection.png")
Image("figures/selection.png", width=820)
%%
**Ten days or more of day trading.** This is the paper's minimum for ranking a trader. With fewer days, one lucky afternoon decides everything.

**At most 200 trades on an average day.** This takes out the fastest bots. Slower ones are still in, because nothing in the data says who is a person. One large order can be filled in several trades, so the limit is looser for some accounts than for others.

**Eligible for an independent evaluation.** I had already looked at some of these accounts, either in earlier research or in the first version of this experiment. Keeping them would have let what I already knew into the sample, so I left them out on purpose. The only random step is the last one, where 10,000 of the {{n(sel_kept[4])}} eligible accounts were drawn with equal chances.

**What went wrong.** Another {{n(sel_missing)}} accounts met the rules and could not be drawn, because they were missing from my list of accounts. I built that list mostly from monthly snapshots of balances. An account that arrived, traded and emptied its balance between two snapshots never appeared. Fewer than five of them were active in the second period, so even in the worst case they move the main percentages by about 0.2 of a point.

The same list has a subtler flaw. Some of its sources are dated after the first period, which gives accounts that lasted longer more chances to be on it. Of the 10,000 drawn, 374 appear only in those later sources. Without them the main result is 35.8% against 25.2%, where the full sample gives 35.0% against 25.0%. I kept the original sample, since replacing it after seeing the results would be a worse problem.

The complete record of what was left out is in [SAMPLE_SELECTION.md](SAMPLE_SELECTION.md).
%%
## What I publish

`data/accounts.csv` has one row for each of the 10,000 accounts.
%% code
data = pd.read_csv("data/accounts.csv")
print("rows:", len(data), "| active in the second period:", data.active_2.sum())
data.head(6)
%%
There are no addresses, coins, dates or dollar amounts, and the rows are in random order. That alone would not be enough. Trades are public, so someone could compute every account's return and look for a match. To prevent it, I rounded each return, to 1, 5 or 20 basis points, until the row looked the same as at least five eligible accounts. In {{n(blank)}} rows even that failed, and the return is blank.

The code that processed all 316 days and drew the sample is not in this folder, because it works with account-level records. The files in `data/` can be reanalysed here, and the steps above can be repeated on any day of raw trades, but the sample itself can't be rebuilt from this folder alone.

Next, the experiment: `02_experiment.ipynb`.

**Source of the trades.** Hydromancer, *Reservoir: Hyperliquid historical market data* (https://hydromancer.xyz/docs/reservoir), downloaded from [Hugging Face](https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir), CC BY 4.0. The files in `data/` are my own summaries.
