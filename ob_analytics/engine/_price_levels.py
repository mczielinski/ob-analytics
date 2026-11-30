"""The book at L2, kept one depth row at a time.

:class:`PriceLevelBook` owns the arrays that the compiled depth replay works
on.  The depth summary and the book snapshots in :mod:`ob_analytics.depth`
are built on it.
"""

from __future__ import annotations

import numpy as np

from ob_analytics.engine import _depth_replay


class PriceLevelBook:
    """The book at L2: the size resting at each price level, kept one row at a time.

    Each side is a set of parallel numpy arrays, read ascending by price, so
    the best ask is the first entry of its side and the best bid the last.
    The rows are applied by a loop that numba compiles to machine code.

    :meth:`update` applies one row of the depth table: a positive volume sets
    the size at that price, and zero removes the price level.  Every level is
    kept until its own row removes it, as in the depth table, even when a
    quote on the other side crosses it.

    The touch the book reports is uncrossed.  :meth:`quoted_bids` and
    :meth:`quoted_asks` leave out the crossed levels at each side's best end,
    by the rule of :func:`~ob_analytics.engine.crossed_prefix_counts`, which
    ``order_book(..., uncross=True)`` also uses: while the best bid is at or
    above the best ask, the level updated less recently is left out.  A level
    left out is not lost: once the quote that crossed it goes, the level is
    quoted again, even if it is stale, as the depth table still holds it.

    Recency is the order the rows are applied in, one price level at a time.
    ``order_book`` applies the rule to orders by their receive timestamps, so
    the two can differ: at one instant the depth summary follows the row
    order, where ``order_book`` leaves out the bid; and a new order at a stale
    price makes the whole level recent here, while ``order_book`` still sees
    the stale order as old.

    :class:`~ob_analytics.depth.DepthSummaryEngine` builds the depth summary on
    this class, so the
    quoted levels here are the depth summary's book after every row.

    The arrays :attr:`bid_prices`, :attr:`ask_prices` and the other array
    properties return, and those the ``quoted_*`` methods return, are views of
    the book's own storage, so a later :meth:`update` can change them.  Copy
    one to keep it.

    Parameters
    ----------
    price_dtype : numpy dtype, optional
        The dtype prices are held in: ``int64`` ticks (the default), or
        ``float64`` for a depth table already converted to the quote currency.
    """

    __slots__ = (
        "_ask_prices",
        "_ask_stamps",
        "_ask_volumes",
        "_bid_prices",
        "_bid_stamps",
        "_bid_volumes",
        "_meta",
    )

    def __init__(self, price_dtype: type | np.dtype = np.int64) -> None:
        # Each side's arrays have room for more levels than it holds; the
        # level counts and the crossed counts are in ``_meta``.  Each side
        # keeps its best price last, so the asks are stored descending and
        # read through a reversed view.
        self._ask_prices: np.ndarray = np.empty(0, dtype=price_dtype)
        self._ask_volumes: np.ndarray = np.empty(0, dtype=np.float64)
        self._bid_prices: np.ndarray = np.empty(0, dtype=price_dtype)
        self._bid_volumes: np.ndarray = np.empty(0, dtype=np.float64)
        # When each level was last set, as a count of updates applied.
        self._ask_stamps: np.ndarray = np.empty(0, dtype=np.int64)
        self._bid_stamps: np.ndarray = np.empty(0, dtype=np.int64)
        self._meta: np.ndarray = np.zeros(_depth_replay.META_SIZE, dtype=np.int64)

    @property
    def bid_prices(self) -> np.ndarray:
        """Every bid level's price, ascending."""
        return self._bid_prices[: self._meta[_depth_replay.META_BIDS]]

    @property
    def bid_volumes(self) -> np.ndarray:
        """Every bid level's volume, in the order of :attr:`bid_prices`."""
        return self._bid_volumes[: self._meta[_depth_replay.META_BIDS]]

    @property
    def ask_prices(self) -> np.ndarray:
        """Every ask level's price, ascending."""
        return self._ask_prices[: self._meta[_depth_replay.META_ASKS]][::-1]

    @property
    def ask_volumes(self) -> np.ndarray:
        """Every ask level's volume, in the order of :attr:`ask_prices`."""
        return self._ask_volumes[: self._meta[_depth_replay.META_ASKS]][::-1]

    @property
    def crossed_bids(self) -> int:
        """How many of the highest bids the quoted book leaves out."""
        return int(self._meta[_depth_replay.META_CROSSED_BIDS])

    @property
    def crossed_asks(self) -> int:
        """How many of the lowest asks the quoted book leaves out."""
        return int(self._meta[_depth_replay.META_CROSSED_ASKS])

    def update(self, price: float, volume: float, side: int) -> bool:
        """Apply one depth row and return whether the other side's quote changed.

        Parameters
        ----------
        price : int or float
            The price level, in the book's price units.
        volume : float
            The size now resting at *price*; ``0`` removes the level.
        side : int
            ``0`` for a bid, ``1`` for an ask (the codes of
            :class:`ob_analytics.engine.Direction`).

        Returns
        -------
        bool
            ``True`` when the row changed which levels of the other side are
            quoted, so that side's quoted book changed too.
        """
        self._make_room(side)
        return bool(
            _depth_replay.apply_row(
                self._bid_prices,
                self._bid_volumes,
                self._bid_stamps,
                self._ask_prices,
                self._ask_volumes,
                self._ask_stamps,
                self._meta,
                price,
                volume,
                side,
            )
        )

    def quoted_bids(self) -> tuple[np.ndarray, np.ndarray]:
        """The quoted bid levels, ascending by price: prices and volumes."""
        n = self._meta[_depth_replay.META_BIDS] - self.crossed_bids
        return self._bid_prices[:n], self._bid_volumes[:n]

    def quoted_asks(self) -> tuple[np.ndarray, np.ndarray]:
        """The quoted ask levels, ascending by price: prices and volumes."""
        n = self._meta[_depth_replay.META_ASKS] - self.crossed_asks
        return self._ask_prices[:n][::-1], self._ask_volumes[:n][::-1]

    def _make_room(self, side: int) -> None:
        """Give *side* room for one more level, doubling its arrays if full."""
        if side == 1:
            if self._meta[_depth_replay.META_ASKS] == self._ask_prices.size:
                self._ask_prices = _depth_replay.grown(self._ask_prices)
                self._ask_volumes = _depth_replay.grown(self._ask_volumes)
                self._ask_stamps = _depth_replay.grown(self._ask_stamps)
        elif self._meta[_depth_replay.META_BIDS] == self._bid_prices.size:
            self._bid_prices = _depth_replay.grown(self._bid_prices)
            self._bid_volumes = _depth_replay.grown(self._bid_volumes)
            self._bid_stamps = _depth_replay.grown(self._bid_stamps)

    def _write_side(
        self, side: int, bps: int, bins: int, breaks: np.ndarray, out: np.ndarray
    ) -> None:
        """Write one side's depth summary columns into the row *out*."""
        _depth_replay.write_side(
            self._bid_prices,
            self._bid_volumes,
            self._ask_prices,
            self._ask_volumes,
            self._meta,
            side,
            bps,
            bins,
            breaks,
            out,
        )

    def _replay(
        self,
        prices: np.ndarray,
        volumes: np.ndarray,
        sides: np.ndarray,
        bps: int,
        bins: int,
        result: np.ndarray,
    ) -> None:
        """Apply every row and write the depth summary row after each into *result*."""
        (
            self._bid_prices,
            self._bid_volumes,
            self._bid_stamps,
            self._ask_prices,
            self._ask_volumes,
            self._ask_stamps,
        ) = _depth_replay.replay(
            self._bid_prices,
            self._bid_volumes,
            self._bid_stamps,
            self._ask_prices,
            self._ask_volumes,
            self._ask_stamps,
            self._meta,
            prices,
            volumes,
            sides,
            bps,
            bins,
            result,
        )
