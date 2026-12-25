"""HTTP-level tests for authentication and per-user API state."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from src.stock_screener import auth, db, jwt_auth, portfolio
from src.stock_screener.earnings_calendar import EarningsInfo


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated API client with a temporary database and portfolio."""

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "api.db")
    monkeypatch.setattr(jwt_auth, "_SECRET_PATH", tmp_path / "jwt.key")
    monkeypatch.setattr(portfolio, "PORTFOLIO_FILE", tmp_path / "portfolio.json")
    monkeypatch.delenv("TSE_ADMIN_USER", raising=False)
    monkeypatch.delenv("TSE_ADMIN_PASSWORD", raising=False)
    with TestClient(create_app()) as client:
        yield client


def _login(client: TestClient, username: str = "alice") -> str:
    auth.create_user(username, "correct-password")
    response = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "correct-password"},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_and_setup_status(api_client: TestClient) -> None:
    health = api_client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    setup = api_client.get("/api/v1/auth/setup-status")
    assert setup.status_code == 200
    assert setup.json() == {"has_users": False, "needs_setup": True}


def test_authentication_and_token_revocation(api_client: TestClient) -> None:
    token = _login(api_client)
    me = api_client.get("/api/v1/auth/me", headers=_headers(token))
    assert me.status_code == 200
    assert me.json()["username"] == "alice"
    assert me.json()["can_send_alerts"] is False

    logout = api_client.post("/api/v1/auth/logout", headers=_headers(token))
    assert logout.status_code == 200
    assert api_client.get("/api/v1/auth/me", headers=_headers(token)).status_code == 401


def test_user_state_round_trip_and_canonical_tickers(api_client: TestClient) -> None:
    token = _login(api_client)
    headers = _headers(token)

    watchlist = api_client.post(
        "/api/v1/me/watchlist",
        headers=headers,
        json={"tickers": ["7203", "6758", "7203.T"]},
    )
    assert watchlist.status_code == 200
    assert set(watchlist.json()) == {"6758", "7203"}

    rows = api_client.put(
        "/api/v1/me/profit-target-rows",
        headers=headers,
        json={
            "rows": [
                {
                    "ticker": "7203.T",
                    "entry_price": 2000,
                    "target_pct": 5,
                    "shares": 100,
                }
            ]
        },
    )
    assert rows.status_code == 200
    assert rows.json()["rows"][0]["ticker"] == "7203.T"
    saved_rows = api_client.get("/api/v1/me/profit-target-rows", headers=headers)
    assert saved_rows.json()["rows"][0]["ticker"] == "7203"

    settings = api_client.put(
        "/api/v1/me/settings/sidebar",
        headers=headers,
        json={
            "capital": 20_000_000,
            "risk_percent": 1.5,
            "hard_stop_percent": 8,
            "lookback_days": 730,
            "language": "VN",
        },
    )
    assert settings.status_code == 200
    assert settings.json()["capital"] == 20_000_000
    assert settings.json()["risk_percent"] == 1.5
    assert settings.json()["hard_stop_percent"] == 8


def test_protected_endpoint_rejects_missing_token(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/portfolio")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_user_portfolios_are_isolated(api_client: TestClient) -> None:
    alice_token = _login(api_client, "alice")
    bob_token = _login(api_client, "bob")

    created = api_client.post(
        "/api/v1/portfolio/positions",
        headers=_headers(alice_token),
        json={
            "ticker": "7203",
            "shares": 100,
            "entry_price": 2000,
            "stop_loss": 1800,
            "strategy": "manual",
            "sector": "Industrials",
        },
    )
    assert created.status_code == 201
    assert [p["ticker"] for p in created.json()["positions"]] == ["7203"]

    bob = api_client.get("/api/v1/portfolio", headers=_headers(bob_token))
    assert bob.status_code == 200
    assert bob.json()["positions"] == []


def test_portfolio_duplicate_and_missing_position_errors(api_client: TestClient) -> None:
    token = _login(api_client)
    payload = {
        "ticker": "7203",
        "shares": 100,
        "entry_price": 2000,
        "stop_loss": 1800,
        "strategy": "manual",
    }
    assert api_client.post(
        "/api/v1/portfolio/positions", headers=_headers(token), json=payload
    ).status_code == 201
    assert api_client.post(
        "/api/v1/portfolio/positions", headers=_headers(token), json=payload
    ).status_code == 409
    assert api_client.post(
        "/api/v1/portfolio/positions/6758/close",
        headers=_headers(token),
        json={"exit_price": 2000, "reason": "MANUAL"},
    ).status_code == 404


def test_position_plans_use_only_fresh_signals_once_per_ticker(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from backend import services

    index = pd.bdate_range("2024-01-01", periods=60)
    frame = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1000.0}, index=index
    )

    class EveryBar(services.VolumeBreakoutStrategy):
        def generate_signals(self, df, ticker):
            kind = services.scan_strategies.__globals__["SignalType"].BUY
            signal = services.scan_strategies.__globals__["Signal"]
            return [
                signal(ticker, kind, "Every", day.to_pydatetime(), 100.0, 95.0) for day in df.index
            ]

    def fetch(self, ticker, *args):
        if ticker == "6758":
            raise RuntimeError("provider down")
        return frame

    monkeypatch.setattr(services.YFinanceDataLoader, "fetch_ohlcv", fetch)
    monkeypatch.setattr(services, "_strategy", lambda name, payload: EveryBar())
    soon = datetime(2024, 4, 1)
    monkeypatch.setattr(
        services.EarningsCalendar,
        "check_batch",
        lambda self, tickers: {
            t: EarningsInfo(t, next_earnings_date=soon, is_upcoming=True) for t in tickers
        },
    )
    headers = _headers(_login(api_client))
    body = api_client.post(
        "/api/v1/signals/scans",
        headers=headers,
        json={"tickers": ["7203", "6758"], "strategies": ["VolumeBreakout", "PullbackMA"]},
    ).json()
    assert body["count"] == 120
    assert [(p["ticker"], p["signal_date"][:10]) for p in body["position_plans"]] == [
        ("7203", str(index[-1].date()))
    ]
    plan = body["position_plans"][0]
    assert plan["shares"] % 100 == 0
    assert (plan["earnings_date"][:10], plan["earnings_risk"]) == ("2024-04-01", "upcoming")

    def unavailable(self, tickers):
        raise services.ProviderBusyError("busy")

    monkeypatch.setattr(services.EarningsCalendar, "check_batch", unavailable)
    (unknown,) = services._plan_earnings(["7203"]).values()
    assert unknown["earnings_risk"] == "unknown"

    mtf = api_client.post(
        "/api/v1/signals/multi-timeframe", headers=headers, json={"tickers": ["6758"]}
    ).json()
    assert mtf["errors"] == [{"ticker": "6758", "error": "data unavailable"}]


def test_one_account_cannot_hold_every_scan_slot(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend import dependencies

    headers = _headers(_login(api_client))
    user = auth.get_by_username("alice")
    url, body = "/api/v1/backtests", {"ticker": "7203"}
    monkeypatch.setitem(dependencies._active_scans, user.id, dependencies.MAX_SCANS_PER_USER)
    busy = api_client.post(url, headers=headers, json=body)
    assert (busy.status_code, busy.headers["retry-after"]) == (503, "5")
    monkeypatch.delitem(dependencies._active_scans, user.id)

    def fail(payload):
        assert dependencies._active_scans[user.id] == 1
        raise RuntimeError("boom")

    monkeypatch.setattr("backend.services.run_backtest", fail)
    with pytest.raises(RuntimeError, match="boom"):
        api_client.post(url, headers=headers, json=body)
    assert not dependencies._active_scans  # the slot is released on failure too


def test_failed_portfolio_alert_is_retried(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _headers(_login(api_client))
    user = auth.get_by_username("alice")
    auth.set_alert_capability(user.id, True)
    position = {"ticker": "7203", "shares": 10, "entry_price": 100, "stop_loss": 95, "sector": "Autos"}
    url = "/api/v1/portfolio/positions"
    below = api_client.post(url, headers=headers, json={**position, "take_profit_levels": [90]})
    assert below.status_code == 422
    added = api_client.post(url, headers=headers, json={**position, "take_profit_levels": [110]})
    assert added.status_code == 201

    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/x")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    outcomes, sent = [False, True, True], []

    def send(self, text: str) -> bool:
        sent.append(text)
        return outcomes[len(sent) - 1]

    monkeypatch.setattr("backend.main.SlackSender.send", send)
    prices = iter([111.0, 105.0, None])
    monkeypatch.setattr(
        portfolio.PortfolioTracker, "_fetch_latest_price", staticmethod(lambda t: next(prices))
    )

    def check() -> dict:
        return api_client.post(
            "/api/v1/portfolio/check", headers=headers, json={"send_alerts": True}
        ).json()

    assert check()["alerts_sent"]["slack"] is False
    assert check()["alerts_sent"]["slack"] is True
    third = check()
    assert third["stale_prices"] == ["7203"]
    assert third["active_alerts"] == ["7203 ¥105: take-profit ¥110 reached"]
    assert len(sent) == 2
    assert "take-profit ¥110 reached" in sent[1]


def test_browser_session_lives_in_a_protected_cookie(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TSE_FORCE_HTTPS_HEADERS", "true")
    api_client.base_url = "https://testserver"
    auth.create_user("alice", "correct-password")
    login = api_client.post(
        "/api/v1/auth/login", json={"username": "alice", "password": "correct-password"}
    )
    cookie = login.headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("httponly", "samesite=strict", "secure", "path=/api/v1"))
    assert api_client.get("/api/v1/auth/me").json()["username"] == "alice"

    changed = api_client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "correct-password", "new_password": "another-password"},
    )
    assert changed.status_code == 200
    assert api_client.get("/api/v1/auth/me").status_code == 200

    assert api_client.post("/api/v1/auth/logout").status_code == 200
    assert "tse_session" not in api_client.cookies
    assert api_client.get("/api/v1/auth/me").status_code == 401
