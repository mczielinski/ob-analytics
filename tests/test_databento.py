"""Tests for the Databento MBO source (issue #100) -- no network, no API key.

Most tests hand the loader a pandas frame of MBO records built by
:func:`mbo_frame`, which is the shape ``DBNStore.to_df(price_type="fixed")``
returns.  That path needs no ``databento`` install, so the action mapping is
covered everywhere.  The tests that read or write a real ``.dbn`` file build
one in memory with ``databento_dbn`` and skip without the extra.
"""

from __future__ import annotations

import importlib.util
import warnings
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from ob_analytics import Pipeline, PipelineConfig
from ob_analytics._utils import empty_events
from ob_analytics._windows import window_bounds
from ob_analytics.book import order_book
from ob_analytics.data import load_data, load_result, save_data
from ob_analytics.databento import (
    DBN_PRICE_DIVISOR,
    F_MAYBE_BAD_BOOK,
    F_MBP,
    F_TOB,
    MAX_ORDER_ID,
    UNDEF_PRICE,
    DatabentoLoader,
    DatabentoSettings,
    DatabentoSource,
    DatabentoTradeReader,
    DatabentoWriter,
    _charge_fills_to_events,
    _Reading,
    read_mbo_frame,
)
from ob_analytics.exceptions import ConfigError
from ob_analytics.protocols import (
    FeedType,
    Level,
    OfflineSource,
    RunContext,
    SequenceKind,
    required_context_of,
    sequence_kind_of,
)
from ob_analytics.quality import DataQualitySummary, data_quality_summary
from ob_analytics.schemas import (
    MAYBE_BAD_BOOK_ATTR,
    SET_ASIDE_ORDERS_ATTR,
    validate_events_df,
    validate_trades_df,
)
from ob_analytics.sources import get_source
from ob_analytics.synth import (
    SynthConfig,
    SynthLoader,
    SynthTradeReader,
    generate_session,
)
from tests._logging import warnings_logged

_DATABENTO_INSTALLED = importlib.util.find_spec("databento") is not None

requires_databento = pytest.mark.skipif(
    not _DATABENTO_INSTALLED, reason="databento is an optional extra"
)

T0 = 1_700_000_000_000_000_000
INSTRUMENT_ID = 1108
PUBLISHER_ID = 2


def px(decimal: float) -> int:
    """Return *decimal* as Databento's fixed-point integer price."""
    return round(decimal * DBN_PRICE_DIVISOR)


def mbo_frame(records: list[tuple], **overrides) -> pd.DataFrame:
    """Build the MBO record frame from ``(order_id, action, side, price, size)``.

    One record per millisecond, in the order given.  ``overrides`` sets a
    whole column (``instrument_id``, ``publisher_id``, ``flags``, ``symbol``)
    for every row.
    """
    n = len(records)
    frame = pd.DataFrame(
        {
            "ts_recv": pd.to_datetime(
                [T0 + i * 1_000_000 + 500 for i in range(n)], utc=True
            ),
            "ts_event": pd.to_datetime(
                [T0 + i * 1_000_000 for i in range(n)], utc=True
            ),
            "action": [r[1] for r in records],
            "side": [r[2] for r in records],
            "price": [r[3] for r in records],
            "size": [r[4] for r in records],
            "order_id": [r[0] for r in records],
            "flags": np.zeros(n, dtype="uint8"),
            "sequence": np.arange(1, n + 1, dtype="uint32"),
            "instrument_id": np.full(n, INSTRUMENT_ID, dtype="uint32"),
            "publisher_id": np.full(n, PUBLISHER_ID, dtype="uint16"),
        }
    )
    for column, value in overrides.items():
        frame[column] = value
    return frame


#: An order added, partly cancelled, twice filled, then taken off the book.
#: Mirrors the life cycle in Databento's own "types of order book events" page.
LIFECYCLE = [
    (1, "A", "B", px(100.25), 100),  # bid 100 @ 100.25
    (2, "A", "A", px(100.35), 50),  # ask  50 @ 100.35
    (1, "C", "B", px(100.25), 40),  # partial cancel -> 60 left
    (0, "T", "B", px(100.35), 20),  # a buyer aggressed
    (2, "F", "A", px(100.35), 20),  # ... against the resting ask
    (2, "M", "A", px(100.35), 30),  # ... leaving 30
    (0, "T", "B", px(100.35), 30),
    (2, "F", "A", px(100.35), 30),
    (2, "C", "A", px(100.35), 30),  # fully executed -> off the book
]


def load(path, config=None, **loader_kwargs):
    """Load *path* and return ``(loader, events)``.

    A list of record tuples is turned into a frame first; anything else — a
    frame, a path, a ``DBNStore`` — goes to the loader as it is.
    """
    if isinstance(path, list):
        path = mbo_frame(path)
    loader = DatabentoLoader(config or _config(), **loader_kwargs)
    return loader, loader.load(path)


def _config(**overrides) -> PipelineConfig:
    """The config the pipeline would build for a Databento run."""
    defaults = DatabentoSource().grid.fields()
    return PipelineConfig(**{**defaults, **overrides})


class TestActionMapping:
    def test_add_cancel_modify_become_canonical_actions(self):
        _, events = load(LIFECYCLE)

        assert list(events["action"]) == [
            "created",
            "created",
            "changed",
            "changed",
            "deleted",
        ]
        assert list(events["id"]) == [1, 2, 1, 2, 2]
        assert list(events["raw_event_type"]) == ["A", "A", "C", "M", "C"]

    def test_volume_is_the_outstanding_size_after_each_event(self):
        _, events = load(LIFECYCLE)

        # A/M state the new total; a partial cancel leaves 100 - 40 = 60.  The
        # final cancel removes 30 that were all executed, so its row carries
        # them as the fill and no cancelled size.
        assert list(events["volume"]) == [100, 50, 60, 30, 0]
        # The record's own size field is kept as provenance.
        assert list(events["raw_size"]) == [100, 50, 40, 30, 30]

    def test_a_fill_is_charged_to_the_next_book_event_for_that_order(self):
        _, events = load(LIFECYCLE)

        by_event = dict(zip(events["event_id"], events["fill"]))
        modify = events.loc[events["raw_event_type"] == "M", "event_id"].iloc[0]
        cancel = events.loc[
            (events["raw_event_type"] == "C") & (events["id"] == 2), "event_id"
        ].iloc[0]
        assert by_event[modify] == 20
        assert by_event[cancel] == 30
        # A cancel the trader asked for is not a fill.
        partial = events.loc[events["id"] == 1, "event_id"].iloc[1]
        assert by_event[partial] == 0

    def test_several_fills_between_book_events_sum_onto_one_event(self):
        _, events = load(
            [
                (1, "A", "A", px(10.00), 100),
                (1, "F", "A", px(10.00), 30),
                (1, "F", "A", px(10.00), 20),
                (1, "M", "A", px(10.00), 50),
            ]
        )
        assert list(events["fill"]) == [0, 50]
        assert list(events["volume"]) == [100, 50]

    def test_modify_for_an_unseen_order_is_an_add(self):
        # Databento's own book builder treats a modify for an unknown order as
        # the record that puts it on the book.
        _, events = load([(7, "M", "B", px(9.99), 25)])
        assert list(events["action"]) == ["created"]
        assert list(events["volume"]) == [25]

    def test_cancel_for_an_unseen_order_deletes_the_size_removed(self):
        _, events = load([(7, "C", "B", px(9.99), 25)])
        assert list(events["action"]) == ["deleted"]
        assert list(events["volume"]) == [25]

    def test_cancel_that_empties_an_order_deletes_it(self):
        _, events = load(
            [
                (1, "A", "B", px(9.99), 30),
                (1, "C", "B", px(9.99), 10),
                (1, "C", "B", px(9.99), 20),
            ]
        )
        assert list(events["action"]) == ["created", "changed", "deleted"]
        assert list(events["volume"]) == [30, 20, 20]

    def test_trade_fill_and_none_records_are_not_book_events(self):
        _, events = load(
            [
                (1, "A", "B", px(9.99), 30),
                (0, "T", "A", px(9.99), 5),
                (0, "N", "N", px(9.99), 0),
            ]
        )
        assert len(events) == 1

    def test_a_modify_that_moves_the_price_is_a_changed_event(self):
        with warnings_logged() as logged:
            _, events = load(
                [
                    (1, "A", "B", px(9.99), 30),
                    (1, "M", "B", px(9.98), 30),
                ]
            )
        assert list(events["action"]) == ["created", "changed"]
        assert list(events["price"]) == [999, 998]
        assert not logged

    def test_a_modify_that_grows_an_order_is_a_changed_event(self):
        with warnings_logged() as logged:
            _, events = load(
                [
                    (1, "A", "B", px(9.99), 30),
                    (1, "M", "B", px(9.99), 45),
                ]
            )
        assert list(events["volume"]) == [30, 45]
        assert not logged

    def test_a_modify_that_executes_and_moves_is_two_rows(self):
        # One record that both executes and moves the order: the fill comes
        # off where the order rested, then a row with no fill moves the rest.
        with warnings_logged() as logged:
            _, events = load(
                [
                    (1, "A", "B", px(9.99), 30),
                    (1, "F", "B", px(9.99), 10),
                    (1, "M", "B", px(9.98), 20),
                ]
            )
        assert list(events["action"]) == ["created", "changed", "changed"]
        assert list(events["fill"]) == [0, 10, 0]
        assert list(events["volume"]) == [30, 20, 20]
        assert list(events["price"]) == [999, 999, 998]
        assert not logged

    def test_the_depth_follows_a_modify_that_executes_and_moves(self):
        result = Pipeline(source=DatabentoSource()).run(
            mbo_frame(
                [
                    (1, "A", "B", px(9.99), 30),
                    (2, "A", "A", px(10.01), 5),
                    (1, "F", "B", px(9.99), 10),
                    (1, "M", "B", px(9.98), 20),
                ]
            )
        )

        assert bid_level_after_each_row(result, 999) == [30, 20, 0]
        assert bid_level_after_each_row(result, 998) == [20]

    def test_a_modify_that_executes_and_grows_is_two_rows(self):
        _, events = load(
            [
                (1, "A", "B", px(9.99), 30),
                (1, "F", "B", px(9.99), 10),
                (1, "M", "B", px(9.99), 25),
            ]
        )
        assert list(events["fill"]) == [0, 10, 0]
        assert list(events["volume"]) == [30, 20, 25]

    def test_two_modifies_that_execute_and_move_follow_the_order(self):
        _, events = load(
            [
                (1, "A", "B", px(9.99), 30),
                (2, "A", "B", px(9.90), 5),
                (1, "F", "B", px(9.99), 10),
                (1, "M", "B", px(9.98), 20),
                (1, "F", "B", px(9.98), 5),
                (1, "M", "B", px(9.97), 15),
            ]
        )
        order = events[events["id"] == 1]
        assert list(order["fill"]) == [0, 10, 0, 5, 0]
        assert list(order["volume"]) == [30, 20, 20, 15, 15]
        # Each fill comes off where the order rested at the time.
        assert list(order["price"]) == [999, 999, 998, 998, 997]

    def test_a_modify_that_only_executes_is_one_row(self):
        _, events = load(LIFECYCLE)
        assert list(events["raw_event_type"]) == ["A", "A", "C", "M", "C"]

    def test_side_becomes_the_resting_direction(self):
        _, events = load([(1, "A", "B", px(9.99), 1), (2, "A", "A", px(10.01), 1)])
        assert list(events["direction"]) == ["bid", "ask"]


class TestBookClear:
    CLEARED: ClassVar[list[tuple]] = [
        (1, "A", "B", px(9.99), 30),
        (2, "A", "A", px(10.01), 40),
        (2, "C", "A", px(10.01), 40),  # gone before the clear
        (0, "R", "N", 0, 0),
        (1, "A", "B", px(9.50), 10),  # the id is reused after the clear
    ]

    def test_resting_orders_are_deleted_at_the_clear(self):
        _, events = load(self.CLEARED)

        cleared = events[events["raw_event_type"] == "R"]
        assert len(cleared) == 1
        assert cleared["id"].iloc[0] == 1
        assert cleared["action"].iloc[0] == "deleted"
        assert cleared["volume"].iloc[0] == 30
        # An order already off the book is not deleted twice.
        assert (events["id"] == 2).sum() == 2

    def test_the_synthetic_delete_sorts_before_the_clear(self):
        _, events = load(self.CLEARED)
        actions = list(events["action"])
        assert actions == ["created", "created", "deleted", "deleted", "created"]

    def test_a_reused_order_id_after_a_clear_is_a_new_order(self):
        _, events = load(self.CLEARED)
        reused = events[events["id"] == 1]
        assert list(reused["action"]) == ["created", "deleted", "created"]
        assert list(reused["price"]) == [999, 999, 950]


class TestTrades:
    def test_fills_become_trades_with_the_aggressor_side_and_a_maker(self):
        loader, events = load(LIFECYCLE)
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)

        assert len(trades) == 2
        # The resting order was a sell, so the aggressor bought.
        assert list(trades["direction"]) == ["buy", "buy"]
        assert list(trades["volume"]) == [20, 30]
        assert list(trades["price"]) == [10035, 10035]
        assert list(trades["maker"]) == [2, 2]
        # Each trade names the book event that took its size off.
        makers = dict(zip(events["event_id"], events["raw_event_type"]))
        assert [makers[e] for e in trades["maker_event_id"]] == ["M", "C"]

    def test_the_taker_is_not_identified(self):
        # A DBN trade record does not reliably carry the aggressing order's id.
        loader, events = load(LIFECYCLE)
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)
        assert trades["taker"].isna().all()
        assert trades["taker_event_id"].isna().all()

    def test_trade_prints_are_used_when_the_file_has_no_fills(self):
        records = [
            (1, "A", "B", px(9.99), 30),
            (0, "T", "A", px(9.99), 12),  # a seller aggressed
            (1, "C", "B", px(9.99), 12),
        ]
        loader, events = load(records)
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)

        assert len(trades) == 1
        assert trades["direction"].iloc[0] == "sell"
        assert trades["volume"].iloc[0] == 12
        assert pd.isna(trades["maker"].iloc[0])

    def test_a_trade_with_no_aggressor_side_is_classified(self):
        # Databento sends no side for auctions, non-displayed orders and
        # off-exchange prints. The pipeline labels those against the
        # reconstructed quotes rather than leaving them unset.
        recs = [
            (1, "A", "B", px(100.00), 10),
            (2, "A", "A", px(100.05), 10),
            (0, "T", "N", px(100.05), 4),
            (2, "C", "A", px(100.05), 4),
        ]
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(recs))

        assert len(result.trades) == 1
        # A print at the ask is a buy.
        assert result.trades["direction"].iloc[0] == "buy"

    def test_a_venue_labelled_side_is_never_overwritten(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        assert list(result.trades["direction"]) == ["buy", "buy"]

    #: One fill of 3 against a resting ask, then a closing-auction print of
    #: 5000 that the publisher sent no fill for.
    AUCTION: ClassVar[list[tuple]] = [
        (1, "A", "B", px(100.00), 100),
        (2, "A", "A", px(100.05), 100),
        (0, "T", "B", px(100.05), 3),
        (2, "F", "A", px(100.05), 3),
        (2, "M", "A", px(100.05), 97),
        (0, "T", "N", px(100.00), 5000),
    ]

    def test_fills_leave_out_a_print_with_no_fill_behind_it(self):
        # The package's loguru logger stays off, so warnings.warn is how the
        # user learns that the trades frame is short.
        with pytest.warns(UserWarning, match=r"fills account for 3 of 5003"):
            result = Pipeline(source=DatabentoSource()).run(mbo_frame(self.AUCTION))
        assert result.trades["volume"].sum() == 3
        assert result.trades["maker"].notna().all()

    def test_prints_keep_the_whole_tape(self):
        source = DatabentoSource(settings=DatabentoSettings(trades_from="prints"))
        result = Pipeline(source=source).run(mbo_frame(self.AUCTION))

        assert list(result.trades["volume"]) == [3, 5000]
        # The venue named the first aggressor; the auction print came with
        # none and is classified against the quotes.
        assert result.trades["direction"].notna().all()
        assert result.trades["direction"].iloc[0] == "buy"
        assert result.trades["maker"].isna().all()

    def test_prints_on_a_file_with_none_give_the_empty_frame(self):
        loader, events = load(
            [
                (1, "A", "A", px(10.00), 10),
                (1, "F", "A", px(10.00), 4),
                (1, "M", "A", px(10.00), 6),
            ]
        )
        reader = DatabentoTradeReader(
            _config(),
            loader=loader,
            settings=DatabentoSettings(trades_from="prints"),
        )
        with pytest.warns(UserWarning, match="has no trade prints") as caught:
            assert reader.load(events, None).empty
        assert len(caught) == 1

    def test_an_unknown_trade_reader_is_refused(self):
        with pytest.raises(ValueError):
            DatabentoSettings(trades_from="both")  # ty: ignore[invalid-argument-type]

    def test_no_trades_at_all_gives_the_empty_frame(self):
        loader, events = load([(1, "A", "B", px(9.99), 30)])
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)
        assert trades.empty
        validate_trades_df(trades)

    def test_the_reader_says_so_when_the_loader_has_not_run(self):
        reader = DatabentoTradeReader(_config(), loader=DatabentoLoader(_config()))
        with pytest.raises(ConfigError, match="has not read a file yet"):
            reader.load(pd.DataFrame(), None)

    def test_a_print_with_no_fill_behind_it_is_left_out(self):
        # An auction print with no passive side: the fills do not add up to
        # the printed volume, and only the fills make trades.  The loader logs
        # the gap so it is not silent.
        loader, events = load(LIFECYCLE + [(0, "T", "B", px(100.40), 500)])
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)
        assert len(trades) == 2
        assert trades["volume"].sum() == 50


class TestDataProblemsWarn:
    """Data problems reach the user as warnings, not only as log lines."""

    def test_cancels_for_orders_never_added_warn(self):
        with pytest.warns(UserWarning, match="2 cancels are for orders with no add"):
            _, events = load(
                [
                    (1, "C", "B", px(100.00), 3),
                    (2, "C", "A", px(100.05), 4),
                    (3, "A", "A", px(100.10), 1),
                ]
            )
        assert list(events["action"]) == ["deleted", "deleted", "created"]

    def test_fills_with_no_book_record_after_them_warn(self):
        with pytest.warns(UserWarning, match="fills have no book record after them"):
            load(
                [
                    (1, "A", "A", px(10.00), 10),
                    (1, "F", "A", px(10.00), 4),
                ]
            )


class TestEncoding:
    def test_fixed_point_prices_become_integer_ticks(self):
        _, events = load([(1, "A", "B", px(123.45), 1)])
        assert events["price"].iloc[0] == 12345
        assert events["price"].dtype == np.int64

    def test_a_coarser_tick_quantises_onto_its_own_grid(self):
        config = _config(tick_size=0.25)
        _, events = load([(1, "A", "B", px(4184.75), 1)], config=config)
        assert events["price"].iloc[0] == 16739  # 4184.75 / 0.25

    def test_sizes_become_integer_lots(self):
        _, events = load([(1, "A", "B", px(1.0), 137)])
        assert events["volume"].iloc[0] == 137
        assert events["volume"].dtype == np.int64

    def test_receive_time_is_the_pipeline_clock_and_event_time_the_venues(self):
        _, events = load([(1, "A", "B", px(1.0), 1)])
        assert str(events["timestamp"].dtype) == "datetime64[ns, UTC]"
        assert str(events["exchange_timestamp"].dtype) == "datetime64[ns, UTC]"
        # ts_recv is 500ns after ts_event in the fixture.
        delta = events["timestamp"].iloc[0] - events["exchange_timestamp"].iloc[0]
        assert delta == pd.Timedelta(500, "ns")

    def test_integer_nanosecond_clocks_are_accepted(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)])
        frame["ts_recv"] = frame["ts_recv"].astype("int64")
        frame["ts_event"] = frame["ts_event"].astype("int64")
        _, events = load(frame)
        assert str(events["timestamp"].dtype) == "datetime64[ns, UTC]"

    def test_the_ordering_keys_are_attached_when_asked_for(self):
        config = _config(track_sequence=True)
        _, events = load(LIFECYCLE, config=config)
        assert list(events["sequence"]) == [1, 2, 3, 6, 9]
        assert list(events["ingest_seq"]) == [0, 1, 2, 3, 4]

    def test_identity_columns_are_attached_when_a_symbol_is_given(self):
        _, events = load([(1, "A", "B", px(1.0), 1)], symbol="AAPL")
        assert list(events["venue"]) == ["databento"]
        assert list(events["symbol"]) == ["AAPL"]

    def test_identity_columns_are_absent_by_default(self):
        _, events = load([(1, "A", "B", px(1.0), 1)])
        assert "venue" not in events.columns


class TestRefusals:
    def test_two_instruments_in_one_file_is_an_error(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1), (2, "A", "A", px(2.0), 1)])
        frame.loc[1, "instrument_id"] = 999
        with pytest.raises(ConfigError, match="instrument_id"):
            load(frame)

    def test_two_publishers_of_one_instrument_is_an_error(self):
        # Two venues quoting the same symbol are two books.
        frame = mbo_frame([(1, "A", "B", px(1.0), 1), (2, "A", "A", px(2.0), 1)])
        frame.loc[1, "publisher_id"] = 41
        with pytest.raises(ConfigError, match="publisher_id"):
            load(frame)

    def test_naming_the_instrument_narrows_a_multi_instrument_file(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1), (2, "A", "A", px(2.0), 1)])
        frame.loc[1, "instrument_id"] = 999
        _, events = load(frame, settings=DatabentoSettings(instrument_id=INSTRUMENT_ID))
        assert list(events["id"]) == [1]

    def test_naming_the_symbol_narrows_a_multi_instrument_file(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1), (2, "A", "A", px(2.0), 1)])
        frame["symbol"] = ["AAPL", "MSFT"]
        frame.loc[1, "instrument_id"] = 999
        _, events = load(frame, settings=DatabentoSettings(raw_symbol="MSFT"))
        assert list(events["id"]) == [2]

    def test_a_filter_that_matches_nothing_is_an_error(self):
        with pytest.raises(ConfigError, match="no records left"):
            load(
                [(1, "A", "B", px(1.0), 1)],
                settings=DatabentoSettings(instrument_id=4242),
            )

    def test_a_filter_on_a_missing_column_is_an_error(self):
        # A file with no symbol mapping carries no ``symbol`` column.
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)])
        assert "symbol" not in frame.columns
        with pytest.raises(ConfigError, match="no such column"):
            load(frame, settings=DatabentoSettings(raw_symbol="AAPL"))

    @pytest.mark.parametrize("flag", [F_TOB, F_MBP])
    def test_aggregated_records_are_refused(self, flag):
        # A top-of-book or price-level publisher's order ids mean nothing, so
        # per-order reconstruction would invent identity the feed never had.
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)], flags=flag)
        with pytest.raises(ConfigError, match="aggregated, not per-order"):
            load(frame)

    def test_an_unknown_action_is_an_error(self):
        # A record whose meaning is unknown has no safe reading, and dropping
        # it silently would take its liquidity out of the book unannounced.
        with pytest.raises(ConfigError, match="action this loader does not know"):
            load([(1, "A", "B", px(1.0), 1), (2, "a", "A", px(2.0), 1)])

    def test_an_order_id_too_big_for_the_schema_is_an_error(self):
        # DBN order ids are unsigned 64-bit; the schema's is signed, so a cast
        # would wrap this to a negative id and could merge two orders.
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)])
        frame["order_id"] = pd.array([MAX_ORDER_ID + 6], dtype="uint64")
        with pytest.raises(ConfigError, match="order id above"):
            load(frame)

    def test_an_order_id_at_the_ceiling_is_accepted(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)])
        frame["order_id"] = pd.array([MAX_ORDER_ID], dtype="uint64")
        _, events = load(frame)
        assert events["id"].iloc[0] == MAX_ORDER_ID

    def test_a_record_with_no_price_is_dropped(self):
        # UNDEF_PRICE is INT64_MAX. Kept, it would rest at ~9.2 billion and be
        # read back as the best bid.
        _, events = load(
            [
                (1, "A", "B", px(100.00), 10),
                (2, "A", "A", px(100.05), 10),
                (3, "A", "B", UNDEF_PRICE, 10),
            ]
        )
        assert list(events["id"]) == [1, 2]
        assert list(events["price"]) == [10000, 10005]

    def test_a_dropped_undefined_price_leaves_the_book_intact(self):
        recs = [
            (1, "A", "B", px(100.00), 10),
            (2, "A", "A", px(100.05), 10),
            (3, "A", "B", UNDEF_PRICE, 10),
        ]
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(recs))
        last = result.depth_summary.iloc[-1]
        assert last["best_bid_price"] == 10000
        assert last["best_ask_price"] == 10005

    def test_a_clear_with_no_price_still_clears(self):
        # A clear's price is never read, so an undefined one is no reason to
        # drop it; dropping it would leave order 1 resting for good.
        _, events = load(
            [
                (1, "A", "B", px(100.00), 10),
                (0, "R", "N", UNDEF_PRICE, 0),
                (2, "A", "B", px(99.00), 5),
            ]
        )
        assert list(events["action"]) == ["created", "deleted", "created"]
        assert list(events["raw_event_type"]) == ["A", "R", "A"]

    def test_a_trade_with_no_price_is_dropped(self):
        loader, events = load(
            [
                (1, "A", "B", px(100.00), 10),
                (0, "T", "A", UNDEF_PRICE, 4),
                (1, "C", "B", px(100.00), 4),
            ]
        )
        trades = DatabentoTradeReader(_config(), loader=loader).load(events, None)
        assert trades.empty

    def test_the_drop_warning_does_not_say_which_way_the_book_is_off(self):
        # A dropped cancel leaves extra size resting, not missing size.  The
        # package's loguru logger stays off, so this is a warnings.warn.
        with pytest.warns(UserWarning, match="dropped") as caught:
            load([(1, "A", "B", px(100.00), 10), (1, "C", "B", UNDEF_PRICE, 10)])
        message = "\n".join(str(w.message) for w in caught)
        assert "dropped 1 of 2 records" in message
        assert "missing whatever liquidity" not in message
        assert "dropped cancel leaves an order resting" in message

    def test_a_book_record_with_no_side_is_dropped(self):
        # Databento states a side on every A/M/C. Without one there is no side
        # of the book to put the order on, and the depth rebuild would drop it
        # while the events frame kept it.
        with pytest.warns(UserWarning, match="dropped 2 of 3 records with no side"):
            _, events = load(
                [
                    (1, "A", "B", px(100.00), 10),
                    (2, "A", "N", px(100.05), 10),
                    (2, "C", "N", px(100.05), 10),
                ]
            )
        assert list(events["id"]) == [1]
        assert events["direction"].notna().all()

    def test_a_frame_missing_a_required_column_is_an_error(self):
        frame = mbo_frame([(1, "A", "B", px(1.0), 1)]).drop(columns=["side"])
        with pytest.raises(ConfigError, match="missing required columns"):
            load(frame)


class TestSource:
    def test_it_is_registered_and_offline_capable(self):
        assert get_source("databento") is DatabentoSource
        assert isinstance(DatabentoSource(), OfflineSource)

    def test_it_declares_its_coordinates(self):
        source = DatabentoSource()
        assert source.level is Level.L3
        assert source.feed_type is FeedType.MATCHED_BOOK
        assert source.name == "databento"

    def test_it_needs_no_run_context(self):
        assert required_context_of(DatabentoSource()) == []

    def test_its_sequence_only_rises(self):
        # Trade and fill records leave the events table, and a file usually
        # holds one instrument of a channel, so a skipped number is normal.
        assert DatabentoSource().sequence_kind is SequenceKind.MONOTONIC
        assert sequence_kind_of(DatabentoSource()) is SequenceKind.MONOTONIC

    def test_its_grid_is_whole_shares(self):
        assert DatabentoSource().grid.lot_size == 1.0

    def test_the_pipeline_picks_up_the_grid(self):
        pipeline = Pipeline(source=DatabentoSource())
        assert pipeline.config.lot_size == 1.0
        assert pipeline.config.volume_decimals == 0

    def test_a_loader_built_by_hand_reads_the_fixed_point_prices(self):
        # The fixed-point scale is the format's, so a loader needs no config
        # to read a price of 100.00 as 10 000 cent ticks.
        by_hand = DatabentoLoader().load(mbo_frame(LIFECYCLE))
        assert by_hand["price"].iloc[0] == 10_025  # 100.25 on a cent tick
        run = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        assert by_hand["price"].tolist() == run.events["price"].tolist()

    def test_the_trade_reader_shares_the_loaders_records(self):
        source = DatabentoSource()
        config = _config()
        ctx = RunContext()
        loader = source.create_loader(config, ctx)
        reader = source.create_trade_reader(config, ctx, loader)
        events = loader.load(mbo_frame(LIFECYCLE))
        assert len(reader.load(events, None)) == 2


class TestPipelineRun:
    def test_a_window_replays_end_to_end(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))

        assert result.level is Level.L3
        validate_events_df(result.events)
        validate_trades_df(result.trades)
        assert len(result.trades) == 2
        assert not result.depth.empty
        assert not result.depth_summary.empty

    def test_the_reconstructed_book_matches_the_records(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))

        # After the whole window: the bid has 60 left at 100.25 and the ask is
        # gone.
        final = result.depth.sort_values("timestamp").drop_duplicates(
            subset=["price", "direction"], keep="last"
        )
        resting = final[final["volume"] > 0]
        assert list(resting["price"]) == [10025]
        assert list(resting["volume"]) == [60]

    def test_the_touch_follows_orders_that_move_and_grow(self):
        # Issue #262: the reconstructed best bid and ask after every record
        # must be the ones the records themselves imply.
        records = [
            (1, "A", "B", px(100.00), 10),
            (2, "A", "A", px(100.10), 20),
            (3, "A", "B", px(99.90), 30),
            (1, "M", "B", px(100.05), 10),  # the best bid moves up
            (2, "M", "A", px(100.08), 25),  # the best ask moves down and grows
            (1, "M", "B", px(99.80), 10),  # the best bid moves away
            (3, "C", "B", px(99.90), 30),
        ]
        # (best bid, its size, best ask, its size) after each record.
        expected = [
            (10000, 10, None, 0),
            (10000, 10, 10010, 20),
            (10000, 10, 10010, 20),
            (10005, 10, 10010, 20),
            (10005, 10, 10008, 25),
            (9990, 30, 10008, 25),
            (9980, 10, 10008, 25),
        ]
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(records))

        # A move writes two depth rows at one instant; the book after the
        # record is the last of them.
        after = result.depth_summary.groupby("timestamp", sort=True).last()
        got = [
            (bid if bid_vol else None, bid_vol, ask if ask_vol else None, ask_vol)
            for bid, bid_vol, ask, ask_vol in after[
                ["best_bid_price", "best_bid_vol", "best_ask_price", "best_ask_vol"]
            ]
            .to_numpy()
            .tolist()
        ]
        assert got == expected


def bid_level_after_each_row(result, price: int) -> list[int]:
    """The size of the bid level at *price* after each depth row that touches it."""
    depth = result.depth
    rows = depth[(depth["direction"] == "bid") & (depth["price"] == price)]
    return list(rows["volume"])


class TestFullExecution:
    """An order filled in full comes off its level once, as a fill.

    Databento reports the execution as ``F`` and then a ``C`` that takes the
    executed size off the book.  The ``deleted`` row then carries the fill,
    and its ``volume`` is the part removed without trading: nothing.
    """

    SHARED_LEVEL: ClassVar[list[tuple]] = [
        (1, "A", "B", px(100.00), 5),  # bid 5 at 100.00
        (2, "A", "B", px(100.00), 3),  # bid 3 at the same price
        (0, "T", "A", px(100.00), 5),  # a seller takes 5
        (1, "F", "B", px(100.00), 5),  # ... all of order 1
        (1, "C", "B", px(100.00), 5),  # ... which leaves the book
        (3, "A", "A", px(100.05), 1),  # an ask, so the book has two sides
    ]

    def test_the_deleted_row_carries_the_fill_and_no_cancelled_size(self):
        _, events = load(self.SHARED_LEVEL)

        deleted = events[events["action"] == "deleted"]
        assert list(deleted["fill"]) == [5]
        assert list(deleted["volume"]) == [0]

    def test_the_other_order_on_the_level_keeps_its_size(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(self.SHARED_LEVEL))

        assert bid_level_after_each_row(result, 10000) == [5, 8, 3]
        last = result.depth_summary.iloc[-1]
        assert (last["best_bid_price"], last["best_bid_vol"]) == (10000, 3)

    def test_a_later_order_on_the_level_adds_to_what_is_left(self):
        records = [*self.SHARED_LEVEL, (4, "A", "B", px(100.00), 4)]
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(records))

        assert bid_level_after_each_row(result, 10000) == [5, 8, 3, 7]

    def test_a_cancel_larger_than_the_order_removes_what_was_resting(self):
        # The records are inconsistent: 8 cancelled from an order of 5.  The
        # row removes the 5 the order had, so the level empties and does not
        # go below zero.
        result = Pipeline(source=DatabentoSource()).run(
            mbo_frame(
                [
                    (1, "A", "B", px(100.00), 5),
                    (2, "A", "B", px(100.00), 3),
                    (1, "C", "B", px(100.00), 8),
                ]
            )
        )

        deleted = result.events[result.events["action"] == "deleted"]
        assert list(deleted["volume"]) == [5]
        assert bid_level_after_each_row(result, 10000) == [5, 8, 3]

    def test_stray_cancels_after_the_delete_remove_nothing(self):
        # Two cancels after the order is gone are inconsistent records; the
        # loader says so (once, with the count) and they remove nothing.
        with pytest.warns(UserWarning, match="2 cancels remove more than") as caught:
            _, events = load(
                [
                    (1, "A", "B", px(100.00), 5),
                    (1, "C", "B", px(100.00), 5),
                    (1, "C", "B", px(100.00), 3),
                    (1, "C", "B", px(100.00), 2),
                ]
            )
        assert len(caught) == 1
        assert list(events["volume"]) == [5, 5, 0, 0]

    def test_a_partial_cancel_after_a_partial_fill_removes_only_the_rest(self):
        # 10 resting, 4 executed, then the trader cancels the 6 left in one
        # record: the cancel takes 10 off the book, 4 of it the fill.
        _, events = load(
            [
                (1, "A", "B", px(100.00), 10),
                (1, "F", "B", px(100.00), 4),
                (1, "C", "B", px(100.00), 10),
            ]
        )
        deleted = events.iloc[-1]
        assert (deleted["action"], deleted["fill"], deleted["volume"]) == (
            "deleted",
            4,
            6,
        )


def assert_changed_rows_follow_the_rule(events: pd.DataFrame) -> None:
    """Each ``changed`` row is an execution or a reduction, never both."""
    previous = events.groupby("id")["volume"].shift()
    changed = events[(events["action"] == "changed") & (events["fill"] > 0)]
    drop = previous[changed.index] - changed["volume"]
    assert (drop == changed["fill"]).all(), events


class TestExecutionThenReduction:
    """A fill and a larger partial cancel become an execution and a reduction.

    Databento reports the execution as ``F`` and then a ``C`` that takes off
    more than was executed.  The schema allows a ``changed`` row to be one or
    the other, so the loader writes two rows for the one ``C``.
    """

    RECORDS: ClassVar[list[tuple]] = [
        (1, "A", "B", px(100.00), 8),  # bid 8 at 100.00
        (0, "T", "A", px(100.00), 3),  # a seller takes 3
        (1, "F", "B", px(100.00), 3),  # ... from order 1
        (1, "C", "B", px(100.00), 5),  # 3 executed and 2 cancelled: 3 left
        (2, "A", "A", px(100.05), 1),  # an ask, so the book has two sides
        (1, "C", "B", px(100.00), 3),  # the rest is cancelled
    ]

    def test_the_cancel_becomes_an_execution_row_and_a_reduction_row(self):
        _, events = load(self.RECORDS[:4])

        assert list(events["action"]) == ["created", "changed", "changed"]
        assert list(events["fill"]) == [0, 3, 0]
        assert list(events["volume"]) == [8, 5, 3]
        assert list(events["raw_event_type"]) == ["A", "C", "C"]
        assert_changed_rows_follow_the_rule(events)

    def test_the_level_empties_when_the_order_leaves(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(self.RECORDS))

        assert bid_level_after_each_row(result, 10000) == [8, 5, 3, 0]

    def test_the_trade_names_the_execution_row_as_its_maker(self):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(self.RECORDS))

        maker = result.trades["maker_event_id"].iloc[0]
        row = result.events.set_index("event_id").loc[maker]
        assert (row["fill"], row["volume"]) == (3, 5)

    def test_event_ids_stay_unique_and_in_order(self):
        _, events = load(self.RECORDS)

        assert list(events["event_id"]) == list(range(1, len(events) + 1))

    def test_a_cancel_smaller_than_the_fill_is_reported(self):
        # 3 executed but only 2 taken off the book: the records disagree.
        with pytest.warns(UserWarning, match="1 cancels or modifies disagree"):
            _, events = load(
                [
                    (1, "A", "B", px(100.00), 8),
                    (1, "F", "B", px(100.00), 3),
                    (1, "C", "B", px(100.00), 2),
                ]
            )
        # The book records win: 6 rest, as the venue's own book says.
        assert list(events["volume"]) == [8, 5, 6]
        assert_changed_rows_follow_the_rule(events)

    def test_a_fill_larger_than_the_order_is_capped_and_reported(self):
        # 8 executed from an order of 5, then a cancel of 2 that leaves 3.
        with pytest.warns(UserWarning, match="1 cancels or modifies disagree"):
            _, events = load(
                [
                    (1, "A", "B", px(100.00), 5),
                    (1, "F", "B", px(100.00), 8),
                    (1, "C", "B", px(100.00), 2),
                ]
            )
        assert list(events["fill"]) == [0, 5, 0]
        assert list(events["volume"]) == [5, 0, 3]
        assert_changed_rows_follow_the_rule(events)


def audit_frame(frame: pd.DataFrame) -> DataQualitySummary:
    """Run *frame* through the pipeline and score it the way ``audit`` does."""
    source = DatabentoSource()
    return Pipeline(_config(track_sequence=True), source=source).run(frame).audit()


class TestSequenceCheck:
    def test_a_complete_window_passes(self):
        # Records 1 to 9 with none missing.  The trade and fill records become
        # trades, so the events keep only 1, 2, 3, 6 and 9 (issue #298).
        summary = audit_frame(mbo_frame(LIFECYCLE))

        assert summary.events_with_sequence == 5
        assert summary.sequence_gaps == 0
        assert summary.ok, [check.detail for check in summary.errors]
        assert "gaps not checked" in summary.render()

    def test_a_sequence_that_goes_back_still_fails(self):
        # The book records are numbered 1, 2, 3, 9 and then 6.
        frame = mbo_frame(
            LIFECYCLE, sequence=np.array([1, 2, 3, 4, 5, 9, 7, 8, 6], dtype="uint32")
        )
        summary = audit_frame(frame)

        assert summary.sequence_out_of_order == 1
        assert not summary.ok
        assert [check.name for check in summary.errors] == ["sequence_out_of_order"]


def flag_one_record(frame: pd.DataFrame, position: int) -> pd.DataFrame:
    """*frame* with ``F_MAYBE_BAD_BOOK`` set on the record at *position*."""
    flags = frame["flags"].to_numpy().copy()
    flags[position] |= F_MAYBE_BAD_BOOK
    return frame.assign(flags=flags)


class TestMaybeBadBook:
    """Records Databento flags after a gap it could not repair (issue #389)."""

    def test_a_flagged_record_warns_on_load_and_is_counted(self):
        frame = flag_one_record(mbo_frame(LIFECYCLE), 5)
        with pytest.warns(UserWarning, match="1 of 9 records carry F_MAYBE_BAD_BOOK"):
            loader, events = load(frame)

        assert loader.maybe_bad_book_records == 1
        assert events.attrs[MAYBE_BAD_BOOK_ATTR] == 1
        # The records are kept.
        assert len(events) == len(load(mbo_frame(LIFECYCLE))[1])

    def test_a_flagged_record_is_an_audit_warning(self):
        frame = flag_one_record(mbo_frame(LIFECYCLE), 5)
        with pytest.warns(UserWarning, match="F_MAYBE_BAD_BOOK"):
            summary = audit_frame(frame)

        assert summary.maybe_bad_book_records == 1
        assert summary.to_dict()["maybe_bad_book_records"] == 1
        # A warning, not an error: the run still passes without --strict.
        assert summary.ok
        assert [check.name for check in summary.warnings] == ["maybe_bad_book"]
        assert "records after a gap   : 1 record(s)" in summary.render()

    def test_a_file_without_the_flag_neither_warns_nor_fails(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*F_MAYBE_BAD_BOOK")
            loader, events = load(mbo_frame(LIFECYCLE))
            summary = audit_frame(mbo_frame(LIFECYCLE))

        assert loader.maybe_bad_book_records == 0
        assert events.attrs[MAYBE_BAD_BOOK_ATTR] == 0
        assert summary.maybe_bad_book_records == 0
        check = next(c for c in summary.checks if c.name == "maybe_bad_book")
        assert check.passed
        assert check.severity == "warning"

    def test_the_count_survives_a_saved_result(self, tmp_path):
        frame = flag_one_record(mbo_frame(LIFECYCLE), 5)
        with pytest.warns(UserWarning, match="F_MAYBE_BAD_BOOK"):
            result = Pipeline(source=DatabentoSource()).run(frame)
        save_data(result, tmp_path / "saved")

        summary = data_quality_summary(
            load_result(tmp_path / "saved").events,
            result.trades,
            feed_type=FeedType.MATCHED_BOOK,
        )
        assert summary.maybe_bad_book_records == 1


#: Records that make an order's state matter across a cut: fills waiting for
#: the record that takes their size off, an execution that also moves the
#: order, a cancel for an order never seen, an id used again after its order
#: left, a clear with orders resting, an id used again after the clear, and
#: fills that never meet a book record.
ACROSS_CUTS = [
    (1, "A", "B", px(100.00), 10),
    (2, "A", "A", px(100.10), 8),
    (3, "A", "B", px(99.90), 5),
    (0, "T", "B", px(100.10), 3),
    (2, "F", "A", px(100.10), 3),
    (2, "C", "A", px(100.10), 3),  # takes the fill off
    (1, "C", "B", px(100.00), 4),  # partial cancel -> 6
    (0, "T", "N", px(100.00), 2),  # a print with no aggressor side
    (1, "F", "B", px(100.00), 2),
    (1, "M", "B", px(100.05), 4),  # executes 2 and moves -> two rows
    (4, "C", "A", px(100.20), 1),  # an order never seen
    (3, "C", "B", px(99.90), 5),  # order 3 leaves the book
    (3, "M", "B", px(99.95), 2),  # ... and its id is used again
    (3, "C", "B", px(99.95), 7),  # removing more than it has
    (5, "A", "A", px(100.30), 4),
    (6, "A", "A", px(100.40), 2),
    (0, "N", "N", px(0.0), 0),
    (5, "F", "A", px(100.30), 1),  # no book record before the clear
    (0, "R", "N", px(0.0), 0),  # clears orders 1, 2, 5 and 6
    (1, "A", "B", px(100.00), 3),  # a new order 1
    (7, "A", "A", px(100.20), 6),
    (7, "F", "A", px(100.20), 2),
    (1, "C", "B", px(100.00), 1),
    (7, "C", "A", px(100.20), 2),
    (8, "A", "B", px(99.80), 4),
    (8, "F", "B", px(99.80), 4),  # the file ends before its book record
]


def load_windows(frame: pd.DataFrame, cuts: list, *, read_size: int = 3):
    """Read *frame* cut at *cuts*; return the loader and the windows."""
    loader = DatabentoLoader(_config())
    loader.read_size = read_size
    return loader, list(loader.load_windows(frame, window_bounds(cuts)))


def cut_sets(frame: pd.DataFrame) -> list[list[pd.Timestamp]]:
    """Every single cut between two records, and a cut between every two."""
    received = list(frame["ts_recv"])
    return [[t] for t in received[1:]] + [received[1:]]


class TestReadingOneWindowAtATime:
    @pytest.mark.parametrize("read_size", [1, 4, 1000])
    def test_the_windows_are_the_whole_read_cut_up(self, read_size):
        frame = mbo_frame(ACROSS_CUTS)
        whole_loader, whole = load(frame)

        for cuts in cut_sets(frame):
            loader, windows = load_windows(frame, cuts, read_size=read_size)

            assert len(windows) == len(cuts) + 1
            joined = pd.concat([w.events for w in windows], ignore_index=True)
            pd.testing.assert_frame_equal(joined, whole)
            pd.testing.assert_frame_equal(
                loader.trade_records, whole_loader.trade_records
            )

    def test_each_window_names_the_events_its_trades_name(self):
        frame = mbo_frame(ACROSS_CUTS)
        whole_loader, _ = load(frame)
        named = whole_loader.trade_records["maker_event_id"].dropna()

        for cuts in cut_sets(frame):
            _, windows = load_windows(frame, cuts)
            for window in windows:
                assert set(window.named_event_ids) <= set(window.events["event_id"])
            assert sorted(int(e) for w in windows for e in w.named_event_ids) == sorted(
                named.astype(int)
            )

    def test_a_fill_waits_for_the_record_after_the_cut(self):
        # The cut falls between order 2's fill and the cancel that takes it
        # off, so the fill is charged in the next window, as in a whole read.
        frame = mbo_frame(ACROSS_CUTS)
        loader, windows = load_windows(frame, [frame["ts_recv"].iloc[5]])

        cancel = windows[1].events.iloc[0]
        assert (cancel["id"], cancel["fill"]) == (2, 3)
        fill = loader.trade_records.iloc[0]
        assert fill["maker_event_id"] == cancel["event_id"]
        assert fill["maker_og"] == cancel["original_number"] == 6

    def test_the_trades_are_built_once_the_last_window_is_read(self):
        frame = mbo_frame(ACROSS_CUTS)
        loader, _ = load(frame)
        whole = DatabentoTradeReader(_config(), loader=loader).load(
            empty_events(), None
        )

        loader = DatabentoLoader(_config())
        windows = loader.load_windows(frame, window_bounds([frame["ts_recv"][9]]))
        next(windows)
        with pytest.raises(ConfigError, match="has not read a file yet"):
            DatabentoTradeReader(_config(), loader=loader).load(empty_events(), None)
        list(windows)

        trades = DatabentoTradeReader(_config(), loader=loader).load(
            empty_events(), None
        )
        pd.testing.assert_frame_equal(trades, whole)

    def test_a_window_with_no_records_has_no_events(self):
        frame = mbo_frame(LIFECYCLE)
        first = frame["ts_recv"].iloc[0]
        cuts = [first - pd.Timedelta(seconds=2), first - pd.Timedelta(seconds=1)]
        _, windows = load_windows(frame, cuts)

        assert [len(w.events) for w in windows] == [0, 0, 5]
        assert list(windows[0].events.columns) == list(windows[2].events.columns)

    def test_records_out_of_receive_order_are_refused(self):
        frame = mbo_frame(LIFECYCLE)
        received = frame["ts_recv"].to_numpy().copy()
        received[[3, 6]] = received[[6, 3]]
        frame["ts_recv"] = received

        with pytest.raises(ConfigError, match="not in receive-time order"):
            load_windows(frame, [frame["ts_recv"].iloc[4]])

    def test_the_book_is_checked_across_every_part(self):
        frame = mbo_frame(LIFECYCLE)
        frame.loc[7, "instrument_id"] = 999

        with pytest.raises(ConfigError, match="instrument_id"):
            load_windows(frame, [frame["ts_recv"].iloc[1]], read_size=2)

    def test_a_filter_keeps_records_from_any_part(self):
        frame = mbo_frame(LIFECYCLE)
        frame.loc[:4, "instrument_id"] = 999
        loader = DatabentoLoader(
            _config(), settings=DatabentoSettings(instrument_id=INSTRUMENT_ID)
        )
        loader.read_size = 2

        windows = list(loader.load_windows(frame, window_bounds([frame["ts_recv"][2]])))

        assert len(windows[1].events) == 2

    def test_a_filter_that_matches_nothing_in_any_part_is_an_error(self):
        loader = DatabentoLoader(
            _config(), settings=DatabentoSettings(instrument_id=4242)
        )
        frame = mbo_frame(LIFECYCLE)
        with pytest.raises(ConfigError, match="no records left"):
            list(loader.load_windows(frame, window_bounds([frame["ts_recv"][2]])))

    def test_flagged_records_warn_once_with_the_whole_count(self):
        frame = flag_one_record(flag_one_record(mbo_frame(LIFECYCLE), 1), 7)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loader, _ = load_windows(frame, list(frame["ts_recv"][1:]), read_size=2)

        messages = [
            str(w.message) for w in caught if "F_MAYBE_BAD_BOOK" in str(w.message)
        ]
        assert messages == [messages[0]]
        assert "2 of 9 records" in messages[0]
        assert loader.maybe_bad_book_records == 2

    @pytest.mark.parametrize("trades_from", ["fills", "prints"])
    def test_a_windowed_run_matches_a_single_run(self, trades_from, tmp_path):
        # Order 3's id used again after it left is left out here: the depth
        # carry between windows does not handle it, whichever way the file
        # is read.
        frame = mbo_frame(ACROSS_CUTS[:12] + ACROSS_CUTS[14:])

        def pipeline() -> Pipeline:
            settings = DatabentoSettings(trades_from=trades_from)
            return Pipeline(source=DatabentoSource(settings=settings))

        single = pipeline().run(frame)
        save_data(single.tables(), tmp_path / "single", config=single.config)
        expected = load_data(tmp_path / "single")

        # A run per cut is slow.  One cut in the middle, with records on each
        # side, then two runs that each cut at every other boundary, so that
        # every boundary is cut once and the book is carried across it.
        received = list(frame["ts_recv"])[1:]
        middle = [received[len(received) // 2]]
        for number, cuts in enumerate((middle, received[::2], received[1::2])):
            out = pipeline().run_windows(frame, cuts, tmp_path / f"w{number}")
            windowed = load_data(out)
            for name in ("trades", "depth", "depth_summary"):
                pd.testing.assert_frame_equal(windowed[name], expected[name], obj=name)
            pd.testing.assert_frame_equal(
                windowed["events"].sort_values("event_id").reset_index(drop=True),
                expected["events"],
                obj="events",
            )
            # The working folder the windows were saved to is gone.
            assert sorted(p.name for p in out.iterdir()) == [
                "depth.parquet",
                "depth_summary.parquet",
                "events.parquet",
                "trades.parquet",
            ]


def final_levels(depth: pd.DataFrame) -> dict[tuple[str, int], int]:
    """Each non-empty price level's size after the last depth row."""
    last = depth.drop_duplicates(subset=["direction", "price"], keep="last")
    last = last[last["volume"] > 0]
    return {
        (str(d), int(p)): int(v)
        for d, p, v in zip(last["direction"], last["price"], last["volume"])
    }


def resting_orders(events: pd.DataFrame) -> set[tuple[int, int, int]]:
    """``(id, price, volume)`` of every order on the per-order book at the end."""
    book = order_book(events)
    return {
        (int(i), int(p), int(v))
        for side in (book.bids, book.asks)
        for i, p, v in zip(side["id"], side["price"], side["volume"])
    }


def dbn_bytes(records: list[tuple], *, dataset="XNAS.ITCH", symbol="AAPL") -> bytes:
    """Encode *records* as a DBN MBO stream (metadata header + records)."""
    from databento_dbn import Action, MBOMsg, Metadata, Schema, Side, SType

    meta = Metadata(
        dataset=dataset,
        start=T0,
        stype_in=SType.from_str("raw_symbol"),
        stype_out=SType.from_str("instrument_id"),
        schema=Schema.from_str("mbo"),
        symbols=[symbol],
    )
    payload = bytearray(meta.encode())
    for i, (order_id, action, side, price, size) in enumerate(records):
        payload += bytes(
            MBOMsg(
                publisher_id=PUBLISHER_ID,
                instrument_id=INSTRUMENT_ID,
                ts_event=T0 + i * 1_000_000,
                order_id=order_id,
                price=price,
                size=size,
                action=Action.from_str(action),
                side=Side.from_str(side),
                ts_recv=T0 + i * 1_000_000 + 500,
                sequence=i + 1,
            )
        )
    return bytes(payload)


@requires_databento
class TestDbnFiles:
    def test_a_dbn_file_replays_through_the_pipeline(self, tmp_path):
        path = tmp_path / "lifecycle.mbo.dbn"
        path.write_bytes(dbn_bytes(LIFECYCLE))

        result = Pipeline(source=DatabentoSource()).run(path)

        assert list(result.events["action"]) == [
            "created",
            "created",
            "changed",
            "changed",
            "deleted",
        ]
        assert len(result.trades) == 2

    @pytest.mark.parametrize(
        ("dataset", "zone"),
        [
            ("XNAS.ITCH", "America/New_York"),
            ("GLBX.MDP3", "America/Chicago"),
            ("OB.ANALYTICS", None),
        ],
    )
    def test_a_run_records_the_zone_of_the_files_venue(self, tmp_path, dataset, zone):
        path = tmp_path / "lifecycle.mbo.dbn"
        path.write_bytes(dbn_bytes(LIFECYCLE, dataset=dataset))

        result = Pipeline(source=DatabentoSource()).run(path)

        assert result.session_tz == zone

    def test_a_windowed_run_records_the_zone_of_the_files_venue(self, tmp_path):
        from ob_analytics.data import load_result

        path = tmp_path / "lifecycle.mbo.dbn"
        path.write_bytes(dbn_bytes(LIFECYCLE))
        middle = pd.Timestamp(T0 + 2_000_000, unit="ns", tz="UTC")

        Pipeline(source=DatabentoSource()).run_windows(path, [middle], tmp_path / "out")

        assert load_result(tmp_path / "out").session_tz == "America/New_York"

    def test_a_frame_clears_the_zone_of_an_earlier_file(self, tmp_path):
        from ob_analytics.databento import DatabentoLoader

        path = tmp_path / "lifecycle.mbo.dbn"
        path.write_bytes(dbn_bytes(LIFECYCLE))
        loader = DatabentoLoader()
        loader.load(path)
        assert loader.session_tz == "America/New_York"

        loader.load(read_mbo_frame(path))

        assert loader.session_tz is None

    def test_audit_passes_a_complete_file(self, tmp_path, cli_runner):
        # Every record is numbered and none is missing, so the file is sound;
        # audit used to report the trade and fill records' numbers as lost.
        path = tmp_path / "lifecycle.mbo.dbn"
        path.write_bytes(dbn_bytes(LIFECYCLE))

        r = cli_runner("audit", str(path), "--source", "databento")

        assert r.returncode == 0, r.stdout + r.stderr
        assert "gaps not checked" in r.stdout

    @pytest.mark.parametrize("name", ["window.mbo.dbn", "window.mbo.dbn.zst"])
    def test_reading_a_file_closes_it(self, tmp_path, name):
        import gc
        import sys
        import warnings

        # databento needs zstandard only before Python 3.14, which has zstd in
        # the standard library.
        if sys.version_info >= (3, 14):
            from compression.zstd import compress
        else:
            from zstandard import ZstdCompressor

            compress = ZstdCompressor().compress

        data = dbn_bytes(LIFECYCLE)
        if name.endswith(".zst"):
            data = compress(data)
        path = tmp_path / name
        path.write_bytes(data)

        # Collect first, so a file another test left open is not reported
        # here; then count only warnings about this test's own file.
        gc.collect()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read_mbo_frame(path)
            gc.collect()
        assert not [
            w
            for w in caught
            if issubclass(w.category, ResourceWarning) and name in str(w.message)
        ]

    def test_a_store_the_caller_opened_is_left_open(self):
        import databento as db

        store = db.DBNStore.from_bytes(dbn_bytes(LIFECYCLE))
        read_mbo_frame(store)
        assert len(read_mbo_frame(store)) == len(LIFECYCLE)

    def test_split_rows_round_trip_through_the_writer(self, tmp_path):
        records = TestExecutionThenReduction.RECORDS
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(records))

        out = DatabentoWriter(result.config).write(
            {"events": result.events}, tmp_path / "out.dbn"
        )
        reloaded = Pipeline(source=DatabentoSource()).run(out)

        columns = ["id", "price", "volume", "action", "direction", "fill"]
        pd.testing.assert_frame_equal(
            result.events[columns].reset_index(drop=True),
            reloaded.events[columns].reset_index(drop=True),
        )
        assert final_levels(reloaded.depth) == final_levels(result.depth)

    def test_an_open_store_is_accepted_too(self):
        import databento as db

        store = db.DBNStore.from_bytes(dbn_bytes(LIFECYCLE))
        _, events = load(store)
        assert len(events) == 5

    def test_a_price_level_schema_is_refused(self, tmp_path):
        from databento_dbn import Metadata, Schema, SType

        meta = Metadata(
            dataset="XNAS.ITCH",
            start=T0,
            stype_in=SType.from_str("raw_symbol"),
            stype_out=SType.from_str("instrument_id"),
            schema=Schema.from_str("mbp-10"),
            symbols=["AAPL"],
        )
        path = tmp_path / "depth.mbp10.dbn"
        path.write_bytes(bytes(meta.encode()))

        with pytest.raises(ConfigError, match="not per-order data"):
            load(path)

    def test_events_round_trip_through_the_writer(self, tmp_path):
        source = DatabentoSource()
        result = Pipeline(source=source).run(mbo_frame(LIFECYCLE))

        out = DatabentoWriter(result.config).write(
            {"events": result.events}, tmp_path / "out.dbn"
        )
        reloaded = Pipeline(source=DatabentoSource()).run(out)

        columns = ["id", "price", "volume", "action", "direction", "fill"]
        pd.testing.assert_frame_equal(
            result.events[columns].reset_index(drop=True),
            reloaded.events[columns].reset_index(drop=True),
        )

    def test_a_synthetic_session_round_trips_with_its_trades_and_book(self, tmp_path):
        # A frame not read from DBN: the synthetic feed's takers carry fills
        # too, and a fully filled order's deleted row has no cancelled size.
        session = generate_session(
            SynthConfig(
                seed=11,
                duration=60.0,
                lot_size=1.0,
                min_size=1.0,
                mean_size=5.0,
                volume_decimals=0,
            )
        )
        config = PipelineConfig(
            tick_size=0.01, lot_size=1.0, price_decimals=2, volume_decimals=0
        )
        result = Pipeline(
            config,
            loader=SynthLoader(session),
            trade_reader=SynthTradeReader(session),
        ).run(None)
        assert len(result.trades) > 50

        path = DatabentoWriter(_config()).write(
            {"events": result.events}, tmp_path / "synth.dbn"
        )
        reloaded = Pipeline(source=DatabentoSource()).run(path)

        trade_columns = ["timestamp", "price", "volume"]
        pd.testing.assert_frame_equal(
            result.trades[trade_columns].reset_index(drop=True),
            reloaded.trades[trade_columns].reset_index(drop=True),
        )
        assert final_levels(reloaded.depth) == final_levels(result.depth)
        assert resting_orders(reloaded.events) == resting_orders(result.events)

    def test_the_toy_session_round_trips_with_its_trades_and_book(self, tmp_path):
        # The toy session has orders that take liquidity and then rest
        # (market-limit), so the writer must drop their aggressor fills and
        # keep them at their own price.
        from ob_analytics.analytics import set_order_types
        from ob_analytics.datasets import toy_events, toy_trades

        trades = toy_trades()
        events = set_order_types(toy_events(), trades)
        assert (events["type"] == "market-limit").any()
        config = _config(tick_size=1.0, price_decimals=0)

        path = DatabentoWriter(config).write(
            {"events": events, "trades": trades}, tmp_path / "toy.dbn"
        )
        reloaded = Pipeline(config, source=DatabentoSource()).run(path)

        trade_columns = ["timestamp", "price", "volume"]
        pd.testing.assert_frame_equal(
            trades[trade_columns].reset_index(drop=True),
            reloaded.trades[trade_columns].reset_index(drop=True),
            check_dtype=False,
        )
        assert resting_orders(reloaded.events) == resting_orders(events)

    @staticmethod
    def _aggressor_that_rests():
        """Bid 2 for 8 at 102 takes the 5 offered at 101 and rests 3 at 102.

        Bitstamp reports the aggressor's fill at the price it traded at.  The
        order is never hit afterwards, so it is classed ``market``.
        """
        from ob_analytics.analytics import set_order_types
        from tests.test_price_level_stranding import _events

        events = _events(
            [
                (1, 1, 0, 101, 5, "ask", "created", 0),
                (2, 2, 1, 102, 8, "bid", "created", 0),
                (3, 2, 2, 101, 3, "bid", "changed", 5),
                (4, 1, 2, 101, 0, "ask", "deleted", 5),
            ]
        )
        trades = pd.DataFrame(
            {
                "timestamp": events["timestamp"].iloc[2:3].to_numpy(),
                "price": [101],
                "volume": [5],
                "maker_event_id": pd.array([4], dtype=object),
                "taker_event_id": pd.array([3], dtype=object),
            }
        )
        events = set_order_types(events, trades)
        assert set(events.loc[events["id"] == 2, "type"]) == {"market"}
        return events, trades

    @pytest.mark.parametrize("with_trades", [True, False])
    def test_an_aggressor_that_rests_is_written_from_where_it_rests(
        self, tmp_path, with_trades
    ):
        events, trades = self._aggressor_that_rests()
        data = (
            {"events": events, "trades": trades} if with_trades else {"events": events}
        )
        config = _config(tick_size=1.0, price_decimals=0)

        path = DatabentoWriter(config).write(data, tmp_path / "taker.dbn")
        reloaded = Pipeline(config, source=DatabentoSource()).run(path)

        assert resting_orders(reloaded.events) == {(2, 102, 3)}
        assert final_levels(reloaded.depth) == {("bid", 102): 3}
        assert list(reloaded.trades["volume"]) == [5]
        # The aggressor joins the book with what it has left.
        rows = reloaded.events[reloaded.events["id"] == 2]
        assert list(rows["action"]) == ["created"]
        assert list(rows["volume"]) == [3]

    def test_the_aggressor_joins_the_book_after_the_makers_it_took(self, tmp_path):
        # In the events the aggressor's row comes before the maker's at the
        # same instant.  Written in that order, its A at 102 would rest above
        # the ask at 101 until the maker's C, a crossed book.
        events, trades = self._aggressor_that_rests()
        config = _config(tick_size=1.0, price_decimals=0)

        path = DatabentoWriter(config).write(
            {"events": events, "trades": trades}, tmp_path / "taker.dbn"
        )
        reloaded = Pipeline(config, source=DatabentoSource()).run(path)

        # The ask is added and taken out, then the bid joins.
        assert list(reloaded.events["id"]) == [1, 1, 2]
        assert list(reloaded.events["action"]) == ["created", "deleted", "created"]

    def test_an_aggressor_cancelled_at_the_same_instant_leaves_nothing(self, tmp_path):
        # Bid 2 takes 5 and its remaining 3 is cancelled at that instant.
        from ob_analytics.analytics import set_order_types
        from tests.test_price_level_stranding import _events

        events, trades = self._aggressor_that_rests()
        events = set_order_types(
            _events(
                [
                    (1, 1, 0, 101, 5, "ask", "created", 0),
                    (2, 2, 1, 102, 8, "bid", "created", 0),
                    (3, 2, 2, 101, 3, "bid", "changed", 5),
                    (4, 1, 2, 101, 0, "ask", "deleted", 5),
                    (5, 2, 2, 102, 3, "bid", "deleted", 0),
                ]
            ),
            trades,
        )
        config = _config(tick_size=1.0, price_decimals=0)

        path = DatabentoWriter(config).write(
            {"events": events, "trades": trades}, tmp_path / "ioc.dbn"
        )
        reloaded = Pipeline(config, source=DatabentoSource()).run(path)

        assert resting_orders(reloaded.events) == set()
        assert final_levels(reloaded.depth) == {}
        rows = reloaded.events[reloaded.events["id"] == 2]
        assert list(rows["action"]) == ["created", "deleted"]

    def test_an_empty_trades_table_is_not_reported(self, tmp_path):
        import warnings

        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            DatabentoWriter(result.config).write(
                {"events": result.events, "trades": pd.DataFrame()},
                tmp_path / "out.dbn",
            )

    def test_unusable_trades_are_reported(self, tmp_path):
        events, trades = self._aggressor_that_rests()
        with pytest.warns(UserWarning, match="taker_event_id"):
            DatabentoWriter(_config(tick_size=1.0, price_decimals=0)).write(
                {"events": events, "trades": trades.drop(columns="taker_event_id")},
                tmp_path / "taker.dbn",
            )

    def test_the_writer_refuses_sizes_that_are_not_whole_units(self, tmp_path):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        # Read with a lot of a hundredth, 100 lots are one unit and 50 are not.
        with pytest.raises(ValueError, match="whole"):
            DatabentoWriter(_config(lot_size=0.01, volume_decimals=2)).write(
                {"events": result.events}, tmp_path / "out.dbn"
            )

    def test_the_writer_refuses_float_sizes_that_are_not_whole_lots(self, tmp_path):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        events = result.events.assign(volume=result.events["volume"].astype(float))
        events.loc[events.index[0], "volume"] = 99.5
        with pytest.raises(ValueError, match="whole"):
            DatabentoWriter(_config()).write({"events": events}, tmp_path / "out.dbn")

    def test_save_data_writes_one_dbn_file_and_refuses_a_folder(self, tmp_path):
        result = Pipeline(source=DatabentoSource()).run(mbo_frame(LIFECYCLE))
        with pytest.raises(ConfigError, match="'databento' writes one file"):
            save_data(result, tmp_path, fmt="databento")
        save_data(result, tmp_path / "events.dbn", fmt="databento")
        assert (tmp_path / "events.dbn").is_file()

    def test_the_source_supplies_a_writer(self):
        writer = DatabentoSource().create_writer(_config(), RunContext())
        assert isinstance(writer, DatabentoWriter)


class TestOffGridPrices:
    """A price between two ticks is refused; a clear's price is never read,
    so it is not checked (#500)."""

    def test_an_off_grid_price_is_refused(self):
        records = [*LIFECYCLE]
        records[0] = (1, "A", "B", px(100.255), 100)
        with pytest.raises(
            ConfigError, match=r"'price' column.*tick_size=0\.01.*100\.255"
        ):
            load(records)

    def test_a_finer_tick_keeps_the_price(self):
        records = [*LIFECYCLE]
        records[0] = (1, "A", "B", px(100.255), 100)
        _, events = load(records, _config(tick_size=0.001, price_decimals=3))
        assert events["price"].iloc[0] == 100_255

    def test_a_midpoint_trade_price_is_not_checked(self):
        # A trade can print between two ticks (a midpoint execution); only a
        # book record's price is held to the grid.
        records = [*LIFECYCLE]
        records[3] = (0, "T", "B", px(100.355), 20)
        _, events = load(records)
        assert len(events) > 0

    def test_a_clear_with_no_price_is_not_checked(self):
        _, events = load([(0, "R", "N", UNDEF_PRICE, 0), *LIFECYCLE])
        assert len(events) > 0


#: The order book above $1 that the stub order below sits next to.
STUB_ID = 9
STUB_ADD = (STUB_ID, "A", "B", px(0.0001), 40)
STUB_CANCEL = (STUB_ID, "C", "B", px(0.0001), 40)
#: A bid priced in $0.0001 steps under $1, as Reg NMS Rule 612 allows, added
#: before the book above $1 and cancelled after it.
WITH_STUB = [STUB_ADD, *LIFECYCLE, STUB_CANCEL]


class TestSubDollarPrices:
    """An order that enters the book under $1 at a price off the cent grid is
    set aside with a warning; every other off-grid book price is refused
    (#558)."""

    def test_a_sub_dollar_order_is_set_aside_with_a_warning(self):
        _, plain = load(LIFECYCLE)
        with pytest.warns(
            UserWarning,
            match=r"set aside 1 order\(s\) \(2 record\(s\)\).*"
            r"tick_size=0\.0001, price_decimals=4",
        ):
            loader, events = load(WITH_STUB)

        assert STUB_ID not in set(events["id"])
        assert loader.set_aside_orders == 1
        columns = ["id", "action", "price", "volume", "direction"]
        pd.testing.assert_frame_equal(events[columns], plain[columns])

    def test_the_finer_tick_keeps_the_order(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loader, events = load(
                WITH_STUB, _config(tick_size=0.0001, price_decimals=4)
            )
        stub = events[events["id"] == STUB_ID]
        assert list(stub["action"]) == ["created", "deleted"]
        assert list(stub["price"]) == [1, 1]
        assert loader.set_aside_orders == 0

    def test_a_sub_dollar_price_on_the_cent_grid_is_kept(self):
        records = [(STUB_ID, "A", "B", px(0.5), 40), *LIFECYCLE]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loader, events = load(records)
        assert events.loc[events["id"] == STUB_ID, "price"].tolist() == [50]
        assert loader.set_aside_orders == 0

    @pytest.mark.parametrize("price", [-0.0001, 0.00005])
    def test_a_price_rule_612_does_not_cover_is_refused(self, price):
        # A negative price (a futures spread) is not a sub-dollar quote, and
        # a price off the $0.0001 grid means the tick size is wrong.
        records = [(STUB_ID, "A", "B", px(price), 40), *LIFECYCLE]
        with pytest.raises(ConfigError, match=r"'price' column"):
            load(records)

    def test_an_order_moved_under_a_dollar_off_the_grid_is_refused(self):
        # The order is on the book already, so setting its later records aside
        # would leave it resting at its old price.
        records = [
            (STUB_ID, "A", "B", px(1.5), 40),
            *LIFECYCLE,
            (STUB_ID, "M", "B", px(0.9999), 40),
        ]
        with pytest.raises(
            ConfigError, match=r"under \$1\.00.*tick_size=0\.0001, price_decimals=4"
        ):
            load(records)

    def test_a_gone_order_given_a_sub_dollar_price_is_refused(self):
        # Before a clear, a reused id is the same order, which has been on the
        # book.
        records = [
            (STUB_ID, "A", "B", px(1.5), 40),
            (STUB_ID, "C", "B", px(1.5), 40),
            *LIFECYCLE,
            STUB_ADD,
        ]
        with pytest.raises(ConfigError, match=r"held earlier, a price under"):
            load(records)

    def test_the_fills_of_a_set_aside_order_go_with_it(self):
        records = [
            STUB_ADD,
            *LIFECYCLE,
            (0, "T", "A", px(0.0001), 10),
            (STUB_ID, "F", "B", px(0.0001), 10),
            (STUB_ID, "C", "B", px(0.0001), 30),
        ]
        with pytest.warns(UserWarning, match=r"1 order\(s\) \(3 record\(s\)\)"):
            loader, events = load(records)
        assert STUB_ID not in set(events["id"])
        assert STUB_ID not in set(loader.trade_records["maker"].dropna())

    def test_a_set_aside_order_reused_after_a_clear_is_a_new_order(self):
        records = [
            STUB_ADD,
            (0, "R", "N", UNDEF_PRICE, 0),
            (STUB_ID, "A", "B", px(100.2), 10),
        ]
        with pytest.warns(UserWarning, match=r"set aside 1 order"):
            _, events = load(records)
        assert events.loc[events["id"] == STUB_ID, "price"].tolist() == [10_020]

    @pytest.mark.parametrize("read_size", [1, 4, 1000])
    def test_the_windows_set_aside_what_the_whole_read_does(self, read_size):
        frame = mbo_frame(WITH_STUB)
        with pytest.warns(UserWarning, match=r"set aside 1 order"):
            whole_loader, whole = load(frame)

        for cuts in cut_sets(frame):
            with pytest.warns(UserWarning, match=r"set aside 1 order"):
                loader, windows = load_windows(frame, cuts, read_size=read_size)
            joined = pd.concat([w.events for w in windows], ignore_index=True)
            pd.testing.assert_frame_equal(joined, whole)
            pd.testing.assert_frame_equal(
                loader.trade_records, whole_loader.trade_records
            )
            assert loader.set_aside_orders == 1


class TestSetAsideCount:
    """The audit reports the orders set aside under $1 (#562)."""

    def test_the_count_is_on_the_events(self):
        with pytest.warns(UserWarning, match=r"set aside 1 order"):
            _, events = load(WITH_STUB)
        assert events.attrs[SET_ASIDE_ORDERS_ATTR] == 1

    def test_a_set_aside_order_is_an_audit_warning(self):
        with pytest.warns(UserWarning, match=r"set aside 1 order"):
            summary = audit_frame(mbo_frame(WITH_STUB))

        assert summary.set_aside_orders == 1
        assert summary.to_dict()["set_aside_orders"] == 1
        # A warning, not an error: the run still passes without --strict.
        assert summary.ok
        assert [check.name for check in summary.warnings] == ["set_aside_orders"]
        assert "tick_size=0.0001, price_decimals=4" in summary.warnings[0].detail
        assert "orders set aside      : 1 order(s)" in summary.render()

    def test_a_run_with_none_set_aside_counts_zero(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*set aside")
            _, events = load(LIFECYCLE)
            summary = audit_frame(mbo_frame(LIFECYCLE))

        assert events.attrs[SET_ASIDE_ORDERS_ATTR] == 0
        assert summary.set_aside_orders == 0
        check = next(c for c in summary.checks if c.name == "set_aside_orders")
        assert check.passed
        assert check.severity == "warning"

    def test_the_count_survives_a_saved_result(self, tmp_path):
        with pytest.warns(UserWarning, match=r"set aside 1 order"):
            result = Pipeline(source=DatabentoSource()).run(mbo_frame(WITH_STUB))
        save_data(result, tmp_path / "saved")

        loaded = load_result(tmp_path / "saved")
        assert loaded.events.attrs[SET_ASIDE_ORDERS_ATTR] == 1
        assert loaded.audit().set_aside_orders == 1

    @pytest.mark.parametrize("caller_loader", [False, True], ids=["windowed", "whole"])
    def test_a_windowed_run_counts_the_whole_input(self, tmp_path, caller_loader):
        # One order set aside in each of two windows.
        second = (STUB_ID + 1, "A", "B", px(0.0002), 10)
        frame = mbo_frame([STUB_ADD, *LIFECYCLE, second])
        cuts = [pd.Timestamp(T0 + 3 * 1_000_000, tz="UTC")]
        loader = DatabentoLoader() if caller_loader else None
        pipeline = Pipeline(source=DatabentoSource(), loader=loader)
        with pytest.warns(UserWarning, match=r"set aside 2 order"):
            out = pipeline.run_windows(frame, cuts, tmp_path / "w")

        assert load_result(out).audit().set_aside_orders == 2


class TestRepeatedFillSlots:
    def test_two_book_records_in_one_slot_are_an_error(self):
        events = pd.DataFrame(
            {
                "epoch": [0, 0],
                "id": [7, 7],
                "book_rank": [0, 0],
                "source_pos": [1, 2],
                "action": ["created", "created"],
                "volume": [5, 5],
                "outstanding": [5, 5],
                "raw_event_type": ["A", "A"],
                "original_number": [1, 2],
                "price": [100, 100],
            }
        )
        fills = pd.DataFrame(
            {"epoch": [0], "id": [7], "book_rank": [-1], "size_lots": [5]}
        )
        work = pd.DataFrame({"epoch": [0, 0]})
        with pytest.raises(ConfigError, match="share an epoch, order id"):
            _charge_fills_to_events(events, fills, work, _Reading(), last=True)
