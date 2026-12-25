---
title: Plug in custom components
---

# Plug in custom components

Every pipeline stage is a [Protocol](../api/protocols.md). Implement the right
method signature on any object and pass it in — no inheritance required.
This page shows the two most common cases: a custom event loader and a custom
trade reader. For the full extension surface (sources, export formats, plot
backends, the live capability, registries), see
[Extending ob-analytics](../extending.md).

## Custom event loader

For non-Bitstamp, non-LOBSTER data, implement the `EventLoader` protocol.
Your loader sets a `session_tz` attribute: the IANA time zone of the venue's
trading session, such as `"America/New_York"`, or `None` when the venue
trades all day on the UTC clock. Your `load` method must return a DataFrame
with the columns subsequent stages consume:

| Column | Type | Notes |
|--------|------|-------|
| `id` | `int64`, or `object` for text ids | Exchange-assigned order identifier |
| `event_id` | `int64` | Sequential, 1-based, unique per event |
| `original_number` | `int64` | Original input row number (stable event order) |
| `timestamp` | `datetime64[ns, UTC]` | Local receive time |
| `exchange_timestamp` | `datetime64[ns, UTC]` | Server time stamp; repeat `timestamp` if the feed has none |
| `price` | `int64` | Order price in integer ticks: the price divided by `config.tick_size` |
| `volume` | `int64` | Remaining size in integer lots: the size divided by `config.lot_size` |
| `action` | categorical | `created` / `changed` / `deleted` |
| `direction` | categorical | `bid` / `ask` |
| `fill` | `int64` | Size executed by this event, in lots (0 for non-fills) |

The columns above are the contract the pipeline reads. Build the frame, then
return `cast_events(events)` from `ob_analytics.schemas`, as the bundled
loaders do, and the dtypes come out right. The pipeline checks the frame and
names any column that is missing or has the wrong dtype. See
[Data Contracts](../api/schemas.md) for the canonical column lists and the
`validate_*` helpers.

### Generic CSV loader

<!-- docs-test: skip needs the reader's own CSV, and its loader is unfinished -->

```python
from pathlib import Path
import pandas as pd
from ob_analytics import Pipeline, PipelineConfig
from ob_analytics.bitstamp import BitstampTradeReader
from ob_analytics.schemas import cast_events

class GenericCsvLoader:
    """Load events from a CSV with different column names."""

    COLUMN_MAP = {
        "order_id": "id",
        "event_time": "timestamp",
        "server_time": "exchange_timestamp",
        "side": "direction",
        "type": "action",
    }
    ACTION_MAP = {"new": "created", "partial_fill": "changed",
                  "fill": "changed", "cancel": "deleted"}
    DIRECTION_MAP = {"buy": "bid", "sell": "ask"}

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.session_tz = None

    def load(self, path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        df = df.rename(columns=self.COLUMN_MAP)
        df["action"] = df["action"].map(self.ACTION_MAP)
        df["direction"] = df["direction"].map(self.DIRECTION_MAP)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["exchange_timestamp"] = pd.to_datetime(df["exchange_timestamp"], utc=True)
        df["price"] = (df["price"] / self.config.tick_size).round()
        df["volume"] = (df["volume"] / self.config.lot_size).round()
        # Compute fill deltas (in lots) and event IDs (see BitstampLoader
        # for reference)
        ...
        return cast_events(df)

result = Pipeline(
    loader=GenericCsvLoader(),
    trade_reader=BitstampTradeReader(),
).run("my_exchange_data/orders.csv")  # requires sibling trades.csv
```

### A feed that sends only each order's new size

Some per-order logs carry no action column: each row gives an order's new
size, and a size of 0 deletes it. A loader can infer the action and the fill by
tracking each order's last size. (For cryptofeed itself you need no loader of
your own: the built-in `cryptofeed` source captures its L3 venues. See
[Capture cryptofeed venues](cryptofeed.md).)

```python
from pathlib import Path
import pandas as pd
from ob_analytics import PipelineConfig
from ob_analytics.schemas import cast_events

class SizeUpdateLoader:
    """Load events from a per-order log of new sizes.

    Size of 0 means deletion. This adapter tracks state to infer
    actions and compute fills. Prices become integer ticks and sizes
    integer lots.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.session_tz = None

    def load(self, path: str | Path) -> pd.DataFrame:
        raw = pd.read_parquet(path)
        raw["ticks"] = (raw["price"] / self.config.tick_size).round().astype("int64")
        raw["lots"] = (raw["size"] / self.config.lot_size).round().astype("int64")
        known_orders: dict[str, int] = {}
        rows = []

        for _, row in raw.iterrows():
            oid = row["order_id"]
            size = row["lots"]
            prev_size = known_orders.get(oid)

            if prev_size is None:
                action, fill = "created", 0
            elif size == 0:
                action, fill = "deleted", prev_size
            else:
                action, fill = "changed", prev_size - size

            if size > 0:
                known_orders[oid] = size
            elif oid in known_orders:
                del known_orders[oid]

            rows.append({
                "id": oid,
                "timestamp": row["receipt_timestamp"],
                "exchange_timestamp": row["exchange_timestamp"],
                "price": row["ticks"],
                "volume": size,
                "action": action,
                "direction": "bid" if row["side"] == "BID" else "ask",
                "fill": fill,
            })

        events = pd.DataFrame(rows)
        for clock in ("timestamp", "exchange_timestamp"):
            events[clock] = pd.to_datetime(events[clock], utc=True)
        events["event_id"] = range(1, len(events) + 1)
        events["original_number"] = events["event_id"]
        return cast_events(events)
```

<!-- docs-test
pd.DataFrame(
    {
        "order_id": ["a", "b", "a", "b", "a"],
        "receipt_timestamp": pd.date_range(
            "2024-01-02 00:00:00", periods=5, freq="s", tz="UTC"
        ),
        "exchange_timestamp": pd.date_range(
            "2024-01-02 00:00:00", periods=5, freq="s", tz="UTC"
        ),
        "price": [100.25, 100.75, 100.25, 100.75, 100.25],
        "size": [1.5, 2.0, 0.5, 0.0, 0.0],
        "side": ["BID", "ASK", "BID", "ASK", "BID"],
    }
).to_parquet("size_updates.parquet")
-->

<!-- docs-test
from ob_analytics import Pipeline
from ob_analytics.schemas import TRADE_DTYPES, empty_frame

events = SizeUpdateLoader().load("size_updates.parquet")
assert events["action"].tolist() == [
    "created", "created", "changed", "deleted", "deleted"
]
assert events["price"].tolist() == [10025, 10075, 10025, 10075, 10025]
assert events["volume"].tolist() == [150_000_000, 200_000_000, 50_000_000, 0, 0]
assert events["fill"].tolist() == [0, 0, 100_000_000, 200_000_000, 50_000_000]
assert str(events["timestamp"].dtype) == "datetime64[ns, UTC]"


class _NoTrades:
    def load(self, events, path):
        return empty_frame(TRADE_DTYPES)


_run = Pipeline(loader=SizeUpdateLoader(), trade_reader=_NoTrades()).run(
    "size_updates.parquet"
)
assert len(_run.events) == 5
-->

!!! note
    A production adapter would handle out-of-order messages, reconnection
    gaps, and exchange-specific quirks. The key point: any object with a
    `load` method returning the right DataFrame works — no subclassing
    required.

## Custom trade reader

Implement `TradeReader` (a `load(events, path) -> DataFrame` method) when
trades come from an API, a database, or a non-CSV layout:

<!-- docs-test: skip its trade reader is a stub that raises -->

```python
import pandas as pd
from ob_analytics import Pipeline, PipelineConfig, sample_csv_path

class ApiTradeReader:
    def load(self, events: pd.DataFrame, path: object) -> pd.DataFrame:
        # Build the canonical trades DataFrame (timestamp, price, volume,
        # direction, maker_event_id, taker_event_id, maker, taker, …)
        raise NotImplementedError

result = Pipeline(
    config=PipelineConfig(),
    trade_reader=ApiTradeReader(),
).run(sample_csv_path())
```

Bundle defaults in a `Source` — see [Protocols](../api/protocols.md) and
[Extending](../extending.md).

## Related

- [Extending ob-analytics](../extending.md) — sources, export formats, plot backends, the live capability, registries
- [Data Contracts](../api/schemas.md) — canonical column lists + validators
