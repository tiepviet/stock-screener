"""
Multi-Timeframe Confirmation — verify signals across daily + weekly.

A signal is "confirmed" when both timeframes agree on direction.
This reduces false signals significantly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .data_loader import BaseDataLoader, YFinanceDataLoader
from .technical_engine import (
    BaseStrategy,
    PullbackMAStrategy,
    Signal,
    SignalType,
    TechnicalEngine,
    VolumeBreakoutStrategy,
    scan_strategies,
)

logger = logging.getLogger(__name__)

WeeklyTrend = Literal["bullish", "bearish", "unknown"]
_AGREES = {SignalType.BUY: "bullish", SignalType.SELL: "bearish"}


@dataclass
class ConfirmedSignal:
    """A signal confirmed by multiple timeframes."""

    ticker: str
    signal_type: SignalType
    strategy: str
    entry_price: float
    stop_loss: float | None
    daily_signal: Signal
    weekly_trend: WeeklyTrend  # as known on the signal date
    weekly_confirmed: bool  # the weekly trend agrees with the signal direction
    confidence: float  # 0.0 to 1.0

    def __str__(self) -> str:
        sl = f" SL={self.stop_loss:.2f}" if self.stop_loss else ""
        wk = " (weekly confirmed)" if self.weekly_confirmed else " (daily only)"
        return (
            f"[{self.signal_type.value}] {self.ticker} "
            f"@ {self.entry_price:.2f} ({self.strategy}) "
            f"conf={self.confidence:.0%}{wk}{sl}"
        )


class MultiTimeframeConfirmer:
    """Confirm trading signals using multiple timeframes.

    Logic:
      - Generate signals on daily timeframe.
      - For each daily signal, check if weekly timeframe also shows
        the same directional bias (above/below key MAs, trend alignment).
      - Assign confidence score based on confirmation level.
    """

    def __init__(
        self,
        loader: BaseDataLoader | None = None,
        strategies: list[BaseStrategy] | None = None,
        min_confidence: float = 0.6,
    ) -> None:
        """Initialize confirmer.

        Args:
            loader: Data loader instance.
            strategies: Strategies to run on daily timeframe.
            min_confidence: Minimum confidence to emit a confirmed signal.
        """
        self.loader = loader or YFinanceDataLoader()
        self.engine = TechnicalEngine()
        self.strategies = strategies or [
            VolumeBreakoutStrategy(),
            PullbackMAStrategy(),
        ]
        self.min_confidence = min_confidence
        self.scan_errors: dict[str, str] = {}

    def confirm(
        self,
        ticker: str,
        daily_df: pd.DataFrame,
        weekly_df: pd.DataFrame,
    ) -> list[ConfirmedSignal]:
        """Check daily signals against weekly trend.

        Args:
            ticker: Raw ticker.
            daily_df: Enriched daily OHLCV.
            weekly_df: Enriched weekly OHLCV.

        Returns:
            List of ConfirmedSignal objects.
        """
        confirmed: list[ConfirmedSignal] = []

        # Generate daily signals
        daily_signals = scan_strategies(daily_df, ticker, self.strategies)

        if not daily_signals:
            return confirmed

        for sig in daily_signals:
            confidence = 0.5  # base confidence (daily only)

            # Weekly trend confirmation: +0.3 — only when the weekly trend
            # AGREES with the signal direction. An unknown trend agrees with
            # nothing.
            weekly_trend = self._weekly_trend(weekly_df, sig.date)
            weekly_confirmed = weekly_trend == _AGREES.get(sig.signal_type)
            if weekly_confirmed:
                confidence += 0.3

            # Check if daily trend also aligns: +0.2 (BUY only — see above)
            daily_trend_up = self._check_daily_trend(daily_df, sig.date)
            if daily_trend_up and sig.signal_type == SignalType.BUY:
                confidence += 0.2

            if confidence >= self.min_confidence:
                confirmed.append(
                    ConfirmedSignal(
                        ticker=ticker,
                        signal_type=sig.signal_type,
                        strategy=sig.strategy,
                        entry_price=sig.price,
                        stop_loss=sig.stop_loss,
                        daily_signal=sig,
                        weekly_trend=weekly_trend,
                        weekly_confirmed=weekly_confirmed,
                        confidence=round(confidence, 2),
                    )
                )

        return confirmed

    def scan_tickers(
        self,
        tickers: list[str],
        lookback_days: int = 545,
    ) -> list[ConfirmedSignal]:
        """Scan multiple tickers with multi-timeframe confirmation.

        Args:
            tickers: List of raw tickers.
            lookback_days: Days of daily data to fetch (>365 for SMA200).

        Returns:
            List of confirmed signals across all tickers.
        """
        from datetime import timedelta

        from .data_loader import jst_now

        end = jst_now().strftime("%Y-%m-%d")
        start = jst_now() - timedelta(days=lookback_days)
        weekly_start = jst_now() - timedelta(days=lookback_days * 2)

        all_confirmed: list[ConfirmedSignal] = []
        self.scan_errors = {}

        for ticker in tickers:
            try:
                # Fetch daily data
                daily = self.loader.fetch_ohlcv(
                    ticker, start.strftime("%Y-%m-%d"), end, "1d"
                )
                daily = self.engine.enrich(daily)

                # Fetch weekly data
                weekly = self.loader.fetch_ohlcv(
                    ticker, weekly_start.strftime("%Y-%m-%d"), end, "1wk"
                )
                weekly = self.engine.enrich(weekly, sma_periods=(10, 20, 50))

                confirmed = self.confirm(ticker, daily, weekly)
                all_confirmed.extend(confirmed)

            except Exception:
                self.scan_errors[ticker] = "data unavailable"
                logger.exception("Multi-timeframe scan failed for %s", ticker)

        return sorted(all_confirmed, key=lambda c: (c.confidence, c.daily_signal.date), reverse=True)

    @staticmethod
    def _weekly_trend(weekly_df: pd.DataFrame, as_of) -> WeeklyTrend:
        """Weekly close vs SMA_20, using only weeks finished by ``as_of``.

        The provider labels a week by its Monday, so the bar is final on the
        Friday four days later. Reading an unfinished or later week would score
        past signals with information nobody had.
        """
        if weekly_df.empty or "SMA_20" not in weekly_df.columns:
            return "unknown"
        finished = weekly_df[weekly_df.index + pd.Timedelta(days=4) <= pd.Timestamp(as_of)]
        if finished.empty:
            return "unknown"
        close, sma20 = finished["Close"].iloc[-1], finished["SMA_20"].iloc[-1]
        if pd.isna(close) or pd.isna(sma20):
            return "unknown"
        return "bullish" if close > sma20 else "bearish"

    def _check_daily_trend(self, daily_df: pd.DataFrame, signal_date) -> bool:
        """Check if daily trend is bullish at signal date (close > SMA_50).

        Signal dates may carry a time component (from ``to_pydatetime()``)
        while the index holds midnight timestamps — try an exact match first,
        then a normalized match, then fall back to the most recent bar at or
        before the signal date. A failed lookup returns False (no boost).
        """
        if "SMA_50" not in daily_df.columns or daily_df.empty:
            return False
        ts = pd.Timestamp(signal_date)
        if pd.isna(ts):
            return False
        if ts in daily_df.index:
            row = daily_df.loc[ts]
        else:
            ts_norm = ts.normalize()
            if ts_norm in daily_df.index:
                row = daily_df.loc[ts_norm]
            else:
                idx = daily_df.index.asof(ts_norm)
                if pd.isna(idx):
                    return False
                row = daily_df.loc[idx]
        try:
            return float(row["Close"]) > float(row["SMA_50"])
        except (TypeError, ValueError):
            return False
