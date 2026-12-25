"""Regression tests for the release blockers listed in AUDIT_PLAN.md."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.stock_screener import alert, auth, data_loader, db, portfolio
from src.stock_screener.alert import AlertScanner, format_summary_report
from src.stock_screener.backtest import Backtester
from src.stock_screener.multi_timeframe import MultiTimeframeConfirmer
from src.stock_screener.price_target import RiskReward
from src.stock_screener.risk_management import PositionPlan, RiskManager
from src.stock_screener.technical_engine import BaseStrategy, Signal, SignalType


def _bars(rows: list[tuple[float, float, float, float]], freq: str = "B") -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["Open", "High", "Low", "Close"],
        index=pd.date_range("2024-01-01", periods=len(rows), freq=freq),
    ).assign(Volume=500_000.0)


def _signal(when, *, ticker: str = "7203", price: float = 100.0, stop: float | None = 95.0,
            kind: SignalType = SignalType.BUY) -> Signal:
    return Signal(ticker, kind, "Test", pd.Timestamp(when).to_pydatetime(), price, stop)


FLAT = (100.0, 101.0, 99.0, 100.0)


# --- B-001: the entry bar itself can hit the stop or the target ---


@pytest.mark.parametrize(
    ("entry_bar", "reason", "price"),
    [
        ((100.0, 101.0, 90.0, 92.0), "STOP_LOSS", 95.0),
        ((100.0, 115.0, 99.0, 112.0), "TAKE_PROFIT", 110.0),
        ((100.0, 115.0, 90.0, 100.0), "STOP_LOSS", 95.0),  # both: assume the worse
    ],
)
def test_entry_bar_can_exit(entry_bar, reason, price) -> None:
    df = _bars([FLAT, entry_bar, FLAT, FLAT])
    bt = Backtester(1_000_000, take_profit_pct=0.10, commission_pct=0, slippage_pct=0)
    trade = bt.run(df, [_signal(df.index[0])], "X", "T").trades[0]
    assert (trade.exit_reason, trade.exit_price) == (reason, pytest.approx(price))
    assert trade.exit_date == trade.entry_date == df.index[1]


def test_no_reentry_at_the_open_of_the_bar_that_closed_the_trade() -> None:
    """An intrabar exit happens after the open, so that open is already gone."""
    df = _bars([FLAT, FLAT, (100.0, 101.0, 90.0, 92.0), FLAT, FLAT])
    bt = Backtester(1_000_000, commission_pct=0, slippage_pct=0)
    result = bt.run(df, [_signal(df.index[0]), _signal(df.index[1])], "X", "T")
    assert result.total_trades == 1


# --- B-002: both sides of the trade pay commission ---


def test_commission_is_charged_on_entry_and_exit_notional() -> None:
    df = _bars([FLAT, FLAT, (100.0, 125.0, 99.0, 120.0), FLAT])
    bt = Backtester(1_000_000, take_profit_pct=0.20, commission_pct=0.01, slippage_pct=0)
    result = bt.run(df, [_signal(df.index[0])], "X", "T")
    trade = result.trades[0]
    assert trade.entry_fee == pytest.approx(0.01 * 100 * trade.shares)
    assert trade.exit_fee == pytest.approx(0.01 * 120 * trade.shares)
    expected = 20 * trade.shares - trade.entry_fee - trade.exit_fee
    assert trade.pnl == pytest.approx(expected)
    assert result.final_capital == pytest.approx(1_000_000 + expected)


def test_full_capital_position_leaves_room_for_the_entry_fee() -> None:
    df = _bars([FLAT] * 4)
    bt = Backtester(10_000, risk_per_trade=1, commission_pct=0.01, slippage_pct=0)
    result = bt.run(df, [_signal(df.index[0])], "X", "T")
    assert result.trades[0].shares == 99
    assert result.equity_curve.min() >= 0


# --- B-003 / B-005: metrics ---


def _metrics(equity: list[float], periods_per_year: int = 252):
    return Backtester()._compute_metrics(
        [], pd.Series(equity), "X", "T", "2024-01-01", "2024-12-31", periods_per_year
    )


def test_drawdown_percentage_uses_the_peak_before_the_trough() -> None:
    assert _metrics([500.0, 100.0, 1000.0]).max_drawdown_pct == pytest.approx(0.80)


def test_sharpe_is_annualized_by_bar_frequency() -> None:
    equity = [100.0, 102.0, 101.0, 104.0, 103.0]
    ratio = _metrics(equity, 252).sharpe_ratio / _metrics(equity, 52).sharpe_ratio
    assert ratio == pytest.approx(np.sqrt(252 / 52), rel=0.01)


def test_max_holding_days_means_calendar_days_on_weekly_bars() -> None:
    df = _bars([FLAT] * 30, freq="W-MON")
    bt = Backtester(1_000_000, max_holding_days=60, commission_pct=0, slippage_pct=0)
    trade = bt.run(df, [_signal(df.index[0])], "X", "T").trades[0]
    assert trade.exit_reason == "MAX_HOLD"
    assert 60 <= (trade.exit_date - trade.entry_date).days < 67


# --- B-004: risk and capital are ceilings ---


@pytest.mark.parametrize(("capital", "price", "stop"), [(100_000, 60_000, 57_000), (5_000, 6_000, 5_990)])
def test_one_share_over_budget_is_not_sized(capital, price, stop) -> None:
    plan = RiskManager(capital).calculate_position(_signal("2024-01-01", price=price, stop=stop))
    assert plan.shares == 0
    df = _bars([(price, price, price, price)] * 3)
    result = Backtester(capital, slippage_pct=0).run(
        df, [_signal(df.index[0], price=price, stop=stop)], "X", "T"
    )
    assert result.total_trades == 0


# --- B-007: weekly state is the one known on the signal date ---


class _FixedStrategy(BaseStrategy):
    name = "Fixed"

    def __init__(self, *signals: Signal) -> None:
        self._signals = list(signals)

    def generate_signals(self, df: pd.DataFrame, ticker: str) -> list[Signal]:
        return self._signals


def _weekly(closes: list[float]) -> pd.DataFrame:
    index = pd.date_range("2023-01-02", periods=len(closes), freq="W-MON")
    return pd.DataFrame({"Close": closes, "SMA_20": 100.0}, index=index)


def _confirm(kind: SignalType, when, weekly: pd.DataFrame):
    daily = _bars([FLAT] * 3)
    strategy = _FixedStrategy(_signal(when, kind=kind))
    return MultiTimeframeConfirmer(
        loader=object(), strategies=[strategy], min_confidence=0
    ).confirm("7203", daily, weekly)[0]


def test_weekly_trend_does_not_look_ahead() -> None:
    weekly = _weekly([90.0] * 10 + [110.0] * 10)
    assert _confirm(SignalType.BUY, weekly.index[5], weekly).weekly_trend == "bearish"
    # Mid-week, the bar that will close bullish on Friday is not known yet.
    midweek = weekly.index[10] + pd.Timedelta(days=2)
    assert _confirm(SignalType.BUY, midweek, weekly).weekly_trend == "bearish"
    friday = weekly.index[10] + pd.Timedelta(days=4)
    assert _confirm(SignalType.BUY, friday, weekly).weekly_trend == "bullish"


def test_bearish_week_confirms_sell_and_unknown_confirms_nothing() -> None:
    weekly = _weekly([90.0] * 10)
    sell = _confirm(SignalType.SELL, weekly.index[-1], weekly)
    assert (sell.weekly_confirmed, sell.confidence) == (True, 0.8)
    unknown = _confirm(SignalType.SELL, "2024-01-01", weekly.iloc[:0])
    assert (unknown.weekly_trend, unknown.weekly_confirmed, unknown.confidence) == (
        "unknown", False, 0.5,
    )


# --- D-001: the provider's end date is exclusive ---


def test_fetch_includes_the_requested_end_date(tmp_cache, monkeypatch) -> None:
    import yfinance

    seen = {}

    def fake_download(ticker, **kwargs):
        seen.update(kwargs)
        return _bars([FLAT])

    monkeypatch.setattr(yfinance, "download", fake_download)
    data_loader.YFinanceDataLoader().fetch_ohlcv("7203", "2026-12-01", "2026-12-31")
    assert (seen["start"], seen["end"]) == ("2026-12-01", "2027-01-01")


# --- D-002: alerts carry only fresh signals, once ---


class _Sender:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.sent: list[str] = []

    def send(self, text: str) -> bool:
        self.sent.append(text)
        return self.ok


@pytest.fixture
def alert_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "alerts.db")


def _scanner(monkeypatch, now: datetime, telegram, slack, frame: pd.DataFrame) -> AlertScanner:
    monkeypatch.setattr(data_loader, "jst_now", lambda: now.replace(tzinfo=data_loader.JST))
    signals = [_signal(day, ticker="7203") for day in frame.index]
    scanner = AlertScanner(
        ["7203"], strategies=[_FixedStrategy(*signals)],
        telegram_sender=telegram, slack_sender=slack,
    )
    scanner.loader = type("L", (), {"fetch_ohlcv": lambda self, *a: frame})()
    return scanner


def test_scan_reports_only_the_latest_finished_session(alert_db, monkeypatch) -> None:
    frame = _bars([FLAT] * 5)  # Mon 1 Jan .. Fri 5 Jan 2024
    closed = _scanner(monkeypatch, datetime(2024, 1, 5, 16, 5), _Sender(), _Sender(), frame)
    assert [s.date.day for s in closed.scan()["7203"]] == [5]
    trading = _scanner(monkeypatch, datetime(2024, 1, 5, 11, 0), _Sender(), _Sender(), frame)
    assert [s.date.day for s in trading.scan()["7203"]] == [4]


def test_new_only_delivery_is_once_per_channel_and_retries_failures(alert_db, monkeypatch) -> None:
    telegram, slack = _Sender(), _Sender(ok=False)
    scanner = _scanner(
        monkeypatch, datetime(2024, 1, 5, 16, 5), telegram, slack, _bars([FLAT] * 5)
    )
    results = scanner.scan()
    assert scanner.deliver_results(results, new_only=True) is True
    slack.ok = True
    scanner.deliver_results(results, new_only=True)
    scanner.deliver_results(results, new_only=True)
    assert (len(telegram.sent), len(slack.sent)) == (1, 2)
    assert "2024-01-05" in telegram.sent[0]


def test_truncated_report_keeps_html_balanced() -> None:
    results = {f"T{i}": [_signal("2024-01-01", ticker=f"T{i}")] for i in range(300)}
    text = format_summary_report(results, "2024-01-01")
    assert len(text) <= alert._MAX_ALERT_MESSAGE_CHARS
    assert text.count("<code>") == text.count("</code>")


# --- P-005 / P-007: portfolio alerts survive a failed delivery ---


def _tracker(tmp_path, monkeypatch) -> portfolio.PortfolioTracker:
    monkeypatch.setattr(portfolio, "PORTFOLIO_FILE", tmp_path / "portfolio.json")
    tracker = portfolio.PortfolioTracker(user_id=31)
    plan = PositionPlan("7203", 100.0, 95.0, 10, 1000.0, 50.0, 0.0, "manual")
    tracker.add_position(plan, sector="Autos", take_profit_levels=[110.0, 120.0])
    return tracker


def _reprice(tracker, price: float) -> dict[str, str]:
    with tracker.transaction() as locked:
        locked.positions["7203"].update_price(price)
        locked.full_check()
        return locked.active_alerts()


def test_undelivered_take_profit_is_offered_again(tmp_path, monkeypatch) -> None:
    tracker = _tracker(tmp_path, monkeypatch)
    active = _reprice(tracker, 111.0)
    assert len(active) == 1
    claims = tracker.claim_alert_events(active, ("telegram",))
    tracker.record_alert_delivery("telegram", claims["telegram"], delivered=False)
    # The price has fallen back since, but nobody has been told yet.
    active = _reprice(tracker, 105.0)
    claims = tracker.claim_alert_events(active, ("telegram",))
    assert len(claims["telegram"]) == 1
    tracker.record_alert_delivery("telegram", claims["telegram"], delivered=True)
    assert tracker.claim_alert_events(_reprice(tracker, 105.0), ("telegram",)) == {}


def test_new_event_does_not_resend_old_ones_and_recurrence_alerts_again(
    tmp_path, monkeypatch
) -> None:
    tracker = _tracker(tmp_path, monkeypatch)

    def deliver(price: float) -> list[str]:
        claims = tracker.claim_alert_events(_reprice(tracker, price), ("telegram",))
        keys = claims.get("telegram", [])
        tracker.record_alert_delivery("telegram", keys, delivered=True)
        return [key.split(":", 1)[1] for key in keys]

    assert deliver(111.0) == ["take_profit:110.0"]
    assert deliver(121.0) == ["take_profit:120.0"]
    assert deliver(94.0) == ["stop_loss"]
    assert deliver(100.0) == []
    assert deliver(94.0) == ["stop_loss"]


# --- P-006: reward only counts in the direction of the trade ---


def test_target_on_the_wrong_side_has_no_reward() -> None:
    assert RiskReward(entry=1000, stop_loss=950, target=900).ratio == 0
    assert RiskReward(entry=1000, stop_loss=1050, target=1100).ratio == 0


# --- SEC-006: strangers cannot lock the owner out ---


def test_remote_failures_do_not_lock_out_a_familiar_address(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(auth, "verify_password", lambda plain, hashed: plain == "correct-password")
    auth.create_user("alice", "correct-password")
    assert auth.attempt_login("alice", "correct-password", ip="10.0.0.1")[1] is None
    for i in range(auth.MAX_ACCOUNT_FAILED_ATTEMPTS):
        auth.attempt_login("alice", "wrong", ip=f"203.0.113.{i}")
    assert auth.attempt_login("alice", "correct-password", ip="198.51.100.9")[1] == "locked"
    assert auth.attempt_login("alice", "correct-password", ip="10.0.0.1")[1] is None
    assert auth.clear_failed_logins("alice") == auth.MAX_ACCOUNT_FAILED_ATTEMPTS
    assert auth.attempt_login("alice", "correct-password", ip="198.51.100.9")[1] is None


def test_dividend_yield_is_a_fraction(monkeypatch, tmp_path) -> None:
    """Yahoo sends 2.82 for 2.82%; read as a fraction it passes every filter."""
    from types import SimpleNamespace

    import yfinance as yf

    monkeypatch.setattr(data_loader, "FUND_CACHE_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "_fund_cache_mem", type(data_loader._fund_cache_mem)())
    monkeypatch.setattr(yf, "Ticker", lambda t: SimpleNamespace(info={"dividendYield": 2.82}))
    fundamentals = data_loader.YFinanceDataLoader().fetch_fundamentals("7203")
    assert fundamentals["dividend_yield"] == pytest.approx(0.0282)


def test_sizes_are_whole_lots() -> None:
    signal = _signal("2024-01-01", price=1000.0, stop=950.0)
    assert RiskManager(1_550_000, lot_size=100).calculate_position(signal).shares == 300
    assert RiskManager(400_000, lot_size=100).calculate_position(signal).shares == 0
    assert RiskManager(400_000).calculate_position(signal).shares == 80
