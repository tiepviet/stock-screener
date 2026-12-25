"""
Backtesting Engine — simulate strategy performance on historical data.

Simulates trades using Signal outputs, tracks P/L, and computes
performance metrics: win rate, Sharpe ratio, max drawdown, CAGR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .risk_management import whole_lots
from .technical_engine import BaseStrategy, Signal, SignalType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trade model
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    """A completed (closed) trade."""

    ticker: str
    strategy: str
    entry_date: datetime
    entry_price: float
    stop_loss: float = 0.0
    exit_date: datetime | None = None
    exit_price: float | None = None
    shares: int = 0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""
    entry_fee: float = 0.0
    exit_fee: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    def close(
        self,
        exit_date: datetime,
        exit_price: float,
        reason: str = "",
        commission_pct: float = 0.0,
    ) -> float:
        """Close the trade and return the cash received after the exit fee."""
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.exit_reason = reason
        self.exit_fee = commission_pct * exit_price * self.shares
        fees = self.entry_fee + self.exit_fee
        self.pnl = (exit_price - self.entry_price) * self.shares - fees
        self.pnl_pct = self.pnl / (self.entry_price * self.shares)
        return exit_price * self.shares - self.exit_fee


# ---------------------------------------------------------------------------
# Backtest result
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Aggregated results from a backtest run."""

    ticker: str
    strategy: str
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    losing_rate: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    cagr: float
    total_return_pct: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    def summary(self) -> str:
        """Return a formatted summary string."""
        lines = [
            f"=== Backtest: {self.ticker} ({self.strategy}) ===",
            f"Period:        {self.start_date} -> {self.end_date}",
            f"Capital:       ¥{self.initial_capital:,.0f} -> ¥{self.final_capital:,.0f}",
            f"Total Return:  {self.total_return_pct:.2%}",
            f"CAGR:          {self.cagr:.2%}",
            f"Total Trades:  {self.total_trades}",
            f"Win Rate:      {self.win_rate:.1%}",
            f"Avg Win:       {self.avg_win:.2%}",
            f"Avg Loss:      {self.avg_loss:.2%}",
            f"Profit Factor: {self.profit_factor:.2f}",
            f"Sharpe Ratio:  {self.sharpe_ratio:.2f}",
            f"Max Drawdown:  {self.max_drawdown_pct:.2%} (¥{self.max_drawdown:,.0f})",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:
    """Run a strategy over historical data and simulate trades.

    Default rules:
      - Enter on BUY signal at next-bar open, adjusted for slippage.
      - Exit on stop-loss, take-profit, max holding time or end of data. The
        entry bar counts: a stop or target inside it closes the trade.
      - If one bar reaches both the stop and the target, the stop wins.
      - 1 position at a time per ticker.
      - Every fill, entry and exit, pays commission (default 0.1% of its value)
        plus slippage (default 0.1%).
      - A trade that cannot fit one share inside the risk budget is skipped.
    """

    def __init__(
        self,
        initial_capital: float = 10_000_000,
        risk_per_trade: float = 0.01,
        hard_stop_pct: float = 0.07,
        max_holding_days: int = 60,
        take_profit_pct: float = 0.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.001,
        lot_size: int = 1,
    ) -> None:
        """Initialize backtester.

        Args:
            initial_capital: Starting capital in JPY.
            risk_per_trade: Fraction of capital risked per trade.
            hard_stop_pct: Maximum loss before forced exit.
            max_holding_days: Max calendar days to hold before forced exit,
                whatever the bar interval (0 = no limit).
            take_profit_pct: Take-profit threshold from entry (0 = disabled).
            commission_pct: Commission per fill as fraction of its value.
            slippage_pct: Slippage per fill as fraction of price. Buys fill
                worse (entry * (1 + s)), sells fill worse (price * (1 - s)).
            lot_size: Shares per tradable lot.
        """
        if lot_size < 1:
            raise ValueError("lot_size must be at least 1")
        if take_profit_pct < 0:
            raise ValueError("take_profit_pct must be >= 0")
        if not 0 <= commission_pct < 1:
            raise ValueError("commission_pct must be in [0, 1)")
        if not 0 <= slippage_pct < 1:
            raise ValueError("slippage_pct must be in [0, 1)")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        if not 0 < risk_per_trade <= 1:
            raise ValueError("risk_per_trade must be in (0, 1]")
        if not 0 <= hard_stop_pct < 1:
            raise ValueError("hard_stop_pct must be in [0, 1)")
        if max_holding_days < 0:
            raise ValueError("max_holding_days must be >= 0")
        self.lot_size = lot_size
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.hard_stop_pct = hard_stop_pct
        self.max_holding_days = max_holding_days
        self.take_profit_pct = take_profit_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def run(
        self,
        df: pd.DataFrame,
        signals: list[Signal],
        ticker: str,
        strategy_name: str,
    ) -> BacktestResult:
        """Run backtest on enriched OHLCV with pre-computed signals.

        Args:
            df: Enriched OHLCV DataFrame (must have Open, High, Low, Close).
            signals: List of BUY signals from strategy.
            ticker: Raw ticker.
            strategy_name: Strategy name for labeling.

        Returns:
            BacktestResult with metrics and trade log.
        """
        capital = self.initial_capital
        trades: list[Trade] = []
        open_trade: Trade | None = None
        equity = [capital]

        # Build signal lookup: date -> list[BUY Signal] (multiple strategies per bar)
        signal_map: dict[datetime, list[Signal]] = {}
        for sig in signals:
            if sig.signal_type != SignalType.BUY:
                continue
            d = sig.date if isinstance(sig.date, datetime) else pd.Timestamp(sig.date).to_pydatetime()
            signal_map.setdefault(d, []).append(sig)

        prev_date: datetime | None = None
        last_close: float | None = None

        for i in range(len(df)):
            row = df.iloc[i]
            current_date = df.index[i]
            if isinstance(current_date, pd.Timestamp):
                current_date = current_date.to_pydatetime()

            # --- Entry: the signal fired on the PREVIOUS bar, so it fills at
            #     THIS bar's open (no look-ahead). This runs before the exits:
            #     cash from an intrabar exit was not there at the open. ---
            if open_trade is None and prev_date in signal_map:
                open_trade = self._enter(
                    signal_map[prev_date][0], row["Open"], current_date,
                    capital, ticker, strategy_name,
                )
                if open_trade is not None:
                    capital -= open_trade.entry_price * open_trade.shares + open_trade.entry_fee

            # --- Exit, the entry bar included ---
            if open_trade is not None:
                fill = self._exit_fill(open_trade, row, current_date)
                if fill is not None:
                    price, reason = fill
                    capital += open_trade.close(
                        current_date, price * (1 - self.slippage_pct), reason, self.commission_pct
                    )
                    trades.append(open_trade)
                    open_trade = None

            # Track equity; a bar without a close keeps the last known price
            if not pd.isna(row["Close"]):
                last_close = float(row["Close"])
            if open_trade is None:
                equity.append(capital)
            else:
                mark = open_trade.entry_price if last_close is None else last_close
                equity.append(capital + mark * open_trade.shares)

            prev_date = current_date

        # Close any remaining open position at the last valid close
        if open_trade is not None:
            last_date = df.index[-1]
            if isinstance(last_date, pd.Timestamp):
                last_date = last_date.to_pydatetime()
            mark = open_trade.entry_price if last_close is None else last_close
            capital += open_trade.close(
                last_date, mark * (1 - self.slippage_pct), "END_OF_DATA", self.commission_pct
            )
            trades.append(open_trade)
            # Last equity point tracked raw close; align it with realized capital
            equity[-1] = capital

        # --- Compute metrics ---
        equity_series = pd.Series(equity)
        return self._compute_metrics(
            trades=trades,
            equity_curve=equity_series,
            ticker=ticker,
            strategy_name=strategy_name,
            start_date=str(df.index[0].date()),
            end_date=str(df.index[-1].date()),
            periods_per_year=self._periods_per_year(df.index),
        )

    @staticmethod
    def _periods_per_year(index: pd.Index) -> int:
        """Bars per year; the median gap ignores holidays such as Golden Week."""
        gap = index.to_series().diff().median()
        return 52 if not pd.isna(gap) and gap >= pd.Timedelta(days=4) else 252

    def _enter(
        self,
        signal: Signal,
        bar_open: float,
        date: datetime,
        capital: float,
        ticker: str,
        strategy_name: str,
    ) -> Trade | None:
        """Size and open a trade at this bar's open, or None if it cannot fit."""
        if pd.isna(bar_open):
            logger.warning("%s: NaN open on %s — skipping entry.", ticker, date)
            return None
        entry_price = float(bar_open) * (1 + self.slippage_pct)
        hard_stop = entry_price * (1 - self.hard_stop_pct)
        stop_loss = max(signal.stop_loss or hard_stop, hard_stop)
        risk_per_share = entry_price - stop_loss
        if risk_per_share <= 0:
            logger.warning(
                "%s: risk_per_share <= 0 (entry=%.2f, sl=%.2f). Skipping entry.",
                ticker, entry_price, stop_loss,
            )
            return None
        shares = whole_lots(
            min(
                capital * self.risk_per_trade / risk_per_share,
                capital / (entry_price * (1 + self.commission_pct)),
            ),
            self.lot_size,
        )
        if shares == 0:
            logger.info("%s: one lot exceeds the risk or cash limit. Skipping entry.", ticker)
            return None
        return Trade(
            ticker=ticker,
            strategy=strategy_name,
            entry_date=date,
            entry_price=entry_price,
            shares=shares,
            stop_loss=round(stop_loss, 2),
            entry_fee=self.commission_pct * entry_price * shares,
        )

    def _exit_fill(
        self, trade: Trade, row: pd.Series, date: datetime
    ) -> tuple[float, str] | None:
        """Return (price before slippage, reason) if this bar closes the trade."""
        bar_open = float(row["Open"])
        # Stop-loss first (worst case): a gap down below it exits at the open
        if row["Low"] <= trade.stop_loss:
            return min(bar_open, trade.stop_loss), "STOP_LOSS"
        if self.take_profit_pct > 0:
            target = trade.entry_price * (1 + self.take_profit_pct)
            if row["High"] >= target:
                return max(bar_open, target), "TAKE_PROFIT"
        held = (date - trade.entry_date).days
        if 0 < self.max_holding_days <= held and not pd.isna(row["Close"]):
            return float(row["Close"]), "MAX_HOLD"
        return None

    def _compute_metrics(
        self,
        trades: list[Trade],
        equity_curve: pd.Series,
        ticker: str,
        strategy_name: str,
        start_date: str,
        end_date: str,
        periods_per_year: int = 252,
    ) -> BacktestResult:
        """Compute performance metrics from trade list and equity curve."""
        total = len(trades)
        winners = [t for t in trades if t.pnl > 0]
        losers = [t for t in trades if t.pnl <= 0]

        win_rate = len(winners) / total if total > 0 else 0
        losing_rate = len(losers) / total if total > 0 else 0
        avg_win = np.mean([t.pnl_pct for t in winners]) if winners else 0
        avg_loss = np.mean([t.pnl_pct for t in losers]) if losers else 0

        gross_profit = sum(t.pnl for t in winners)
        gross_loss = abs(sum(t.pnl for t in losers))
        profit_factor = 0.0 if total == 0 else (gross_profit / gross_loss if gross_loss > 0 else float("inf"))

        # Sharpe ratio, annualized from the bar interval
        returns = equity_curve.pct_change().dropna()
        if len(returns) > 1 and returns.std() > 0:
            sharpe = (returns.mean() / returns.std()) * np.sqrt(periods_per_year)
        else:
            sharpe = 0.0

        # Max drawdown
        running_max = equity_curve.cummax()
        drawdown = equity_curve - running_max
        max_dd = abs(drawdown.min()) if len(drawdown) > 0 else 0
        # Each point against its own peak: a later, higher peak must not dilute it
        max_dd_pct = abs((drawdown / running_max).min()) if len(drawdown) > 0 else 0

        # CAGR
        final = float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else self.initial_capital
        years = max(1, (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days / 365.25)
        ratio = final / self.initial_capital if self.initial_capital > 0 else 1.0
        # Power on negative base is complex; clamp to 0 (total loss)
        if ratio <= 0:
            cagr = -1.0
        else:
            cagr = ratio ** (1 / years) - 1

        total_return = (final - self.initial_capital) / self.initial_capital

        return BacktestResult(
            ticker=ticker,
            strategy=strategy_name,
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.initial_capital,
            final_capital=round(final, 2),
            total_trades=total,
            winning_trades=len(winners),
            losing_trades=len(losers),
            win_rate=round(win_rate, 4),
            losing_rate=round(losing_rate, 4),
            avg_win=round(float(avg_win), 4),
            avg_loss=round(float(avg_loss), 4),
            profit_factor=round(profit_factor, 2),
            sharpe_ratio=round(float(sharpe), 2),
            max_drawdown=round(max_dd, 2),
            max_drawdown_pct=round(float(max_dd_pct), 4),
            cagr=round(float(cagr), 4),
            total_return_pct=round(float(total_return), 4),
            trades=trades,
            equity_curve=equity_curve,
        )

    def run_multi(
        self,
        df: pd.DataFrame,
        strategy: BaseStrategy,
        ticker: str,
    ) -> BacktestResult:
        """Convenience: enrich df, generate signals, and run backtest.

        Args:
            df: Raw OHLCV DataFrame.
            strategy: Strategy instance with generate_signals().
            ticker: Raw ticker.

        Returns:
            BacktestResult.
        """
        from .technical_engine import TechnicalEngine

        engine = TechnicalEngine()
        enriched = engine.enrich(df)
        signals = strategy.generate_signals(enriched, ticker)
        return self.run(enriched, signals, ticker, strategy.name)
