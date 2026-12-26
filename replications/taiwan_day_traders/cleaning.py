"""From raw trades to one row per account and day. Used by 01_cleaning.ipynb.

The raw files are public: https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir (CC BY 4.0). They contain account addresses.
load_day() replaces each address with a number, so nothing after it can show one.
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REVISION = "62c3c9408a9bcac3de26227aa2d14018480ea4d8"
URL = "https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir/resolve/" + REVISION + "/fills_perp/{market}/fills_perp_{market}_{day}.parquet"
COLUMNS = ["address", "coin", "timestamp", "side", "price", "size", "fee", "start_position"]
SECOND_PERIOD = "2026-04-25"


def get_raw(day, market="hyperliquid", folder="raw"):
    """Path of one raw day. Downloads it (about 180 MB for the day in the notebook) if it is not there yet."""
    path = Path(folder) / f"fills_perp_{market}_{day}.parquet"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(market=market, day=day), path)
    return path


def load_day(path):
    """Read the columns we need, turn decimals into floats and replace each address with a number."""
    table = pq.read_table(path, columns=COLUMNS)
    account = table["address"].combine_chunks().dictionary_encode().indices.to_numpy()
    number = lambda c: pc.cast(table[c], pa.float64(), safe=False).to_numpy()
    return pd.DataFrame({
        "account": account,
        "coin": table["coin"].combine_chunks().dictionary_encode().to_pandas(),
        "time": table["timestamp"].to_pandas(),
        "sign": np.where(pc.equal(table["side"], "buy").to_numpy(), 1, -1),
        "price": number("price"),
        "size": number("size"),
        "fee": number("fee"),
        "start_position": number("start_position"),
    })


def check_day(fills):
    """Checks on a raw day. Each value should be zero, except the first three."""
    ordered = fills.sort_values(["account", "coin"], kind="stable")
    same = (ordered.account.diff() == 0) & (ordered.coin.cat.codes.diff() == 0)
    after = (ordered.start_position + ordered.sign * ordered["size"]).shift()
    gap = (ordered.start_position - after).abs() > 1e-6 * ordered.start_position.abs().clip(lower=1)
    return pd.Series({
        "rows": len(fills),
        "accounts": fills.account.nunique(),
        "coins": fills.coin.nunique(),
        "missing values": int(fills.isna().sum().sum()),
        "rows out of time order": int((fills.time.diff().dt.total_seconds() < 0).sum()),
        "rows with price or size not above zero": int(((fills.price <= 0) | (fills["size"] <= 0)).sum()),
        "bought minus sold, share of the volume": abs((fills.sign * fills["size"] * fills.price).sum()) / (fills["size"] * fills.price).sum(),
        "breaks in an account's position": int((same & gap).sum()),
    }, dtype=object)


def daily_close(fills):
    """Last traded price of each coin in the UTC day."""
    return fills.groupby("coin", observed=True).price.last()


def by_coin(fills, close):
    """One row per account and coin: bought, sold, fees and the day's profit."""
    usd = fills.price * fills["size"]
    buy = fills.sign == 1
    parts = pd.DataFrame({
        "account": fills.account, "coin": fills.coin, "fees": fills.fee, "trades": 1,
        "bought": fills["size"].where(buy, 0), "sold": fills["size"].where(~buy, 0),
        "bought_usd": usd.where(buy, 0), "sold_usd": usd.where(~buy, 0),
    })
    day = parts.groupby(["account", "coin"], observed=True).sum().reset_index()
    still_open = day.bought - day.sold                       # above zero: bought more than sold today
    day["before_fees"] = day.sold_usd - day.bought_usd + still_open * day.coin.map(close).astype(float)
    day["profit"] = day.before_fees - day.fees
    day["day_trade"] = (day.bought > 0) & (day.sold > 0)
    closed = np.minimum(day.bought, day.sold)                # the biased measure: only what was both bought and sold today
    with np.errstate(invalid="ignore", divide="ignore"):
        cost, income = closed * day.bought_usd / day.bought, closed * day.sold_usd / day.sold
    day["round_trips_only"] = (income - cost - day.fees * (cost + income) / (day.bought_usd + day.sold_usd)).where(day.day_trade)
    return day


def by_account(day):
    """One row per account: the day's profit over all coins."""
    out = day.groupby("account").agg(profit=("profit", "sum"), before_fees=("before_fees", "sum"), volume=("bought_usd", "sum"), sold=("sold_usd", "sum"), trades=("trades", "sum"), day_trade=("day_trade", "any"))
    out["volume"] = (out.volume + out.pop("sold")) / 2       # half of everything traded, close to the cost of the positions
    return out


def two_periods(days, minimum=10):
    """days: one row per account and date, with profit, volume and day_trade. Returns one row per account that qualifies in the first period.
    Nothing from the second period decides who qualifies, who counts as a winner or the score."""
    days = days.assign(period=np.where(days.date < SECOND_PERIOD, 1, 2), r=days.profit / days.volume)
    g = days.groupby(["account", "period"]).agg(profit=("profit", "sum"), volume=("volume", "sum"), n=("day_trade", "sum"), mean=("r", "mean"), sd=("r", "std")).unstack()
    out = pd.DataFrame({
        "won_1": g["profit"][1] > 0,
        "score_1": g["mean"][1] / g["sd"][1],
        "active_2": g["n"][2] >= minimum,
        "won_2": (g["profit"][2] > 0).where(g["n"][2] >= minimum),
        "return_2_bp": (g["profit"][2] / g["volume"][2] * 1e4).clip(-100, 100).where(g["n"][2] >= minimum),
    })
    return out[g["n"][1] >= minimum]
