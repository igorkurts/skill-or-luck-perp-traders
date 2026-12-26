# Results

Made by `analysis.py` from the files in `data/`. The follow-up analyses are in `followups.py` and the simulations in `simulate.py` and `rare_skill.py`.

- Accounts drawn: 10,000. Still active (10 or more day-trading days) in the second period: 3,557.
- Made money in the first period: 26.2% of all accounts drawn.
- Fewer than 10 day-trading days in the second period: 58.4% of the winners, 66.6% of the losers.

| Measure | Winners who won again | Losers who won | Everyone | Difference (95% interval) | p |
|---|---|---|---|---|---|
| All trades, open ones valued at the daily close | 35.0% | 25.0% | 28.0% | 10.0 points (6.7 to 13.3) | 0.0001 |
| Only what was bought and sold on the same day (biased) | 64.5% | 18.1% | 34.3% | 46.5 points (43.4 to 49.5) | 0.0001 |

Other measures, added after the main result:

| Measure | Who counts | Accounts | Winners who won again | Losers who won | p |
|---|---|---|---|---|---|
| Own fees | 1 day or more in both periods | 10,000 | 35.1% | 28.8% | 0.0001 |
| Taiwan's costs | 1 day or more in both periods | 10,000 | 21.9% | 13.8% | 0.0001 |
| Before fees | 10 days or more in both periods | 3,557 | 46.3% | 40.5% | 0.0009 |
| Taiwan's costs | 10 days or more in both periods | 3,557 | 12.1% | 7.5% | 0.0039 |
| Average daily return above zero, each day counted the same | 10 days or more in both periods | 3,557 | 43.7% | 35.2% | 0.0001 |
| The same, with Bitcoin's moves removed | 10 days or more in both periods | 3,557 | 42.4% | 36.2% | 0.0002 |
| Whole account, positions carried overnight included | 10 days or more in both periods | 3,557 | 42.2% | 26.4% | 0.0001 |
| Taiwan, worked out from the paper's Table 3, panel A | 1 day or more in both years | all | 33.0% | 16.1% | below 0.01 |

The smallest p-value 10,000 shuffles can give is 0.0001.

| First-period group | Accounts | Mean return in the second period, bp | 95% interval |
|---|---|---|---|
| 1 | 216 | -16.5 | -19.7 to -13.4 |
| 2 | 260 | -16.2 | -19.8 to -12.6 |
| 3 | 301 | -15.3 | -19.2 to -11.6 |
| 4 | 375 | -12.2 | -15.4 to -9.0 |
| 5 | 403 | -13.5 | -16.8 to -10.1 |
| 6 | 399 | -13.0 | -16.5 to -9.5 |
| 7 | 404 | -8.8 | -12.2 to -5.5 |
| 8 | 451 | -12.5 | -15.4 to -9.4 |
| 9 | 394 | -10.7 | -14.3 to -7.2 |
| 10 | 336 | -9.5 | -13.1 to -5.7 |

The gap between winners and losers when only similar accounts are compared (bands made with the first period, added after the main result):

| Profit | Compared within bands of | Bands | Accounts | Gap, points | 95% interval | p |
|---|---|---|---|---|---|---|
| after fees | nothing | 1 | 3,557 | 10.0 | 6.8 to 13.2 | 0.0003 |
| after fees | daily noise | 10 | 3,557 | 8.8 | 5.4 to 12.1 | 0.0003 |
| after fees | days traded | 10 | 3,557 | 9.8 | 6.5 to 13.0 | 0.0003 |
| after fees | fees paid | 10 | 3,557 | 7.0 | 3.7 to 10.2 | 0.0003 |
| after fees | daily noise x days traded | 8 x 4 | 3,557 | 8.4 | 5.0 to 11.8 | 0.0003 |
| after fees | daily noise x days traded x fees paid | 5 x 4 x 5 | 3,473 | 5.3 | 1.8 to 8.6 | 0.0035 |
| after fees | daily noise x days traded x fees paid | 4 x 3 x 3 | 3,557 | 5.7 | 2.3 to 9.1 | 0.0008 |
| after fees | daily noise x days traded x fees paid | 8 x 5 x 5 | 3,311 | 5.0 | 1.4 to 8.4 | 0.0045 |
| before fees | nothing | 1 | 3,557 | 5.7 | 2.5 to 9.0 | 0.0008 |
| before fees | daily noise | 10 | 3,557 | 5.5 | 2.3 to 8.8 | 0.0022 |
| before fees | days traded | 10 | 3,557 | 5.6 | 2.4 to 8.9 | 0.0005 |
| before fees | fees paid | 10 | 3,557 | 5.3 | 2.1 to 8.6 | 0.0022 |
| before fees | daily noise x days traded | 8 x 4 | 3,557 | 5.4 | 2.1 to 8.7 | 0.0013 |
| before fees | daily noise x days traded x fees paid | 5 x 4 x 5 | 3,557 | 5.2 | 1.9 to 8.5 | 0.0008 |
| before fees | daily noise x days traded x fees paid | 4 x 3 x 3 | 3,557 | 5.1 | 1.9 to 8.4 | 0.0015 |
| before fees | daily noise x days traded x fees paid | 8 x 5 x 5 | 3,554 | 4.9 | 1.5 to 8.3 | 0.0040 |
