"""
Data Loader Module — TSE stock data ingestion with caching.

Abstract base class for pluggable data sources (yfinance, J-Quants, Rakuten).
Default implementation uses yfinance with .T suffix auto-append for JP tickers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from . import db

logger = logging.getLogger(__name__)

JST = ZoneInfo("Asia/Tokyo")
# TSE closes at 15:30; free quotes lag by about 20 minutes.
SESSION_FINAL_TIME = "16:00"


def jst_now() -> datetime:
    """Current time in Japan Standard Time (market-local).

    The server may run in any timezone (Render defaults to UTC); trading
    windows, cache freshness and scan dates must be judged in JST.
    """
    return datetime.now(JST)


def finished_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's daily bar while the session can still change it.

    A breakout seen at 10:00 may be gone by the close, so signals are only
    read from sessions that are over.
    """
    now = jst_now()
    if df.empty or f"{now:%H:%M}" >= SESSION_FINAL_TIME or df.index[-1].date() < now.date():
        return df
    return df.iloc[:-1]


# Matches the trailing "{start}_{end}_{interval}" part of an OHLCV cache
# filename (e.g. "..._7203_T_2026-01-01_2026-08-17_1d.parquet").
_CACHE_RANGE_RE = re.compile(
    r"_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})_[a-z0-9]+$",
    re.IGNORECASE,
)

# Caches live under DATA_DIR (TSE_DATA_DIR-aware) so they survive redeploys
# and don't depend on the process working directory.
CACHE_DIR = db.DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
try:
    CACHE_DIR.chmod(0o700)
except OSError:
    pass

# Fundamentals cache: JSON files per ticker, 24h expiry
FUND_CACHE_DIR = CACHE_DIR / "fundamentals"
FUND_CACHE_DIR.mkdir(exist_ok=True)
try:
    FUND_CACHE_DIR.chmod(0o700)
except OSError:
    pass

# Cache schema version, part of the file name. v3 stores dividend_yield as a
# fraction (0.0372); v1 (no suffix) and v2 hold percentages and are never read.
FUND_CACHE_VERSION = 3

# In-memory cache for fundamentals to avoid repeated disk reads
_fund_cache_mem: OrderedDict[str, tuple[datetime, dict]] = OrderedDict()
_FUND_MEM_TTL = timedelta(hours=1)
try:
    _FUND_MEM_MAX_ENTRIES = max(
        16, min(int(os.getenv("TSE_FUND_CACHE_MAX_ENTRIES", "512")), 10_000)
    )
except (TypeError, ValueError):
    _FUND_MEM_MAX_ENTRIES = 512
_CACHE_MAINTENANCE_LOCK = threading.RLock()
_FUND_CACHE_LOCK = threading.RLock()


class ProviderBusyError(RuntimeError):
    """Raised when the bounded provider I/O pool is saturated."""


def _provider_capacity() -> int:
    try:
        value = int(os.getenv("TSE_PROVIDER_MAX_CONCURRENCY", "8"))
    except (TypeError, ValueError):
        value = 8
    return max(1, min(value, 64))


_PROVIDER_SEMAPHORE = threading.BoundedSemaphore(_provider_capacity())
_PROVIDER_RATE_LOCK = threading.Lock()
_PROVIDER_NEXT_CALL = 0.0
try:
    _PROVIDER_MIN_INTERVAL = max(
        0.0,
        min(float(os.getenv("TSE_PROVIDER_MIN_INTERVAL_MS", "0")) / 1000.0, 10.0),
    )
except (TypeError, ValueError):
    _PROVIDER_MIN_INTERVAL = 0.0


@contextmanager
def provider_io_slot() -> Iterator[None]:
    """Limit actual network calls, including calls inside parallel batches."""

    global _PROVIDER_NEXT_CALL
    if not _PROVIDER_SEMAPHORE.acquire(timeout=30):
        raise ProviderBusyError("market data provider capacity is busy")
    try:
        if _PROVIDER_MIN_INTERVAL:
            with _PROVIDER_RATE_LOCK:
                wait_for = max(0.0, _PROVIDER_NEXT_CALL - time.monotonic())
                _PROVIDER_NEXT_CALL = time.monotonic() + _PROVIDER_MIN_INTERVAL
            if wait_for > 0:
                time.sleep(wait_for)
        yield
    finally:
        _PROVIDER_SEMAPHORE.release()


def enforce_cache_quota() -> int:
    """Bound persistent provider-cache growth; return files removed."""

    try:
        max_files = max(100, min(int(os.getenv("TSE_CACHE_MAX_FILES", "2000")), 1_000_000))
    except (TypeError, ValueError):
        max_files = 2000
    try:
        max_bytes = max(
            10 * 1024 * 1024,
            min(
                int(os.getenv("TSE_CACHE_MAX_BYTES", str(512 * 1024 * 1024))),
                100 * 1024 * 1024 * 1024,
            ),
        )
    except (TypeError, ValueError):
        max_bytes = 512 * 1024 * 1024
    with _CACHE_MAINTENANCE_LOCK:
        files = [
            path
            for path in CACHE_DIR.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix in {".parquet", ".json"}
        ]
        files.sort(key=lambda path: path.stat().st_mtime)
        total_bytes = sum(path.stat().st_size for path in files)
        removed = 0
        while files and (len(files) > max_files or total_bytes > max_bytes):
            path = files.pop(0)
            try:
                total_bytes -= path.stat().st_size
                path.unlink()
                removed += 1
            except OSError:
                logger.debug("Could not evict cache file %s", path.name)
        if removed:
            logger.info("Evicted %d provider cache files", removed)
        return removed


def _atomic_write_text(path: Path, payload: str) -> None:
    """Atomically replace a cache text file without following symlinks."""

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


class BaseDataLoader(ABC):
    """Abstract interface for stock data providers.

    Subclasses must implement fetch_ohlcv and fetch_fundamentals.
    This allows swapping yfinance for J-Quants / Rakuten without touching
    downstream code (screener, technical engine, risk, app).
    """

    @abstractmethod
    def fetch_ohlcv(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Fetch OHLCV data.

        Args:
            ticker: Raw ticker symbol (e.g. '7203' or '7203.T').
            start: Start date string 'YYYY-MM-DD'.
            end: End date string 'YYYY-MM-DD'.
            interval: Bar interval ('1d', '1h', '1wk', etc.).

        Returns:
            DataFrame with columns [Open, High, Low, Close, Volume].
        """
        ...

    @abstractmethod
    def fetch_fundamentals(self, ticker: str) -> dict[str, Any]:
        """Fetch fundamental data for a single ticker.

        Args:
            ticker: Raw ticker symbol.

        Returns:
            Dict with keys: pe, pb, roe, eps, dividend_yield, market_cap.
            Values are float or None if unavailable.
        """
        ...

    @abstractmethod
    def fetch_batch_fundamentals(self, tickers: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch fundamentals for several tickers, keyed by the given ticker."""
        ...

    @abstractmethod
    def normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker to the provider's expected format."""
        ...


class YFinanceDataLoader(BaseDataLoader):
    """yfinance implementation with local Parquet/JSON caching.

    Automatically appends '.T' suffix for raw JP tickers (e.g. '7203' -> '7203.T').
    Caches OHLCV to disk to avoid repeated API calls and rate-limit blocks.
    Caches fundamentals to disk + memory for 24h.
    """

    _SUFFIX = ".T"
    _CACHE_EXPIRY_HOURS = 24
    # Caches whose date range ends today may hold a partial bar; refresh them
    # frequently so same-day scans (e.g. 15:30 JST post-close) see fresh data.
    _INTRADAY_CACHE_MINUTES = 30

    def normalize_ticker(self, ticker: str) -> str:
        """Append .T if not already present.

        Raises:
            ValueError: If ticker is empty or contains invalid characters.
        """
        if not ticker or not ticker.strip():
            raise ValueError("Ticker must be non-empty")
        ticker = ticker.strip().upper()
        if any(c in ticker for c in ("/", "\\", " ", "\n", "\t")):
            raise ValueError(f"Invalid ticker: {ticker!r}")
        if not ticker.endswith(self._SUFFIX):
            return ticker + self._SUFFIX
        return ticker

    # --- OHLCV cache ---

    def _cache_path(self, ticker: str, start: str, end: str, interval: str) -> Path:
        # Underscore-escape so distinct tickers can never collide: "X.Y" ->
        # "X_Y", "X_Y" -> "X__Y" (dot and underscore both map to underscore
        # by design, but nested underscores keep them apart).
        safe = ticker.replace("_", "__").replace(".", "_")
        return CACHE_DIR / f"{safe}_{start}_{end}_{interval}.parquet"

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        age = datetime.now() - mtime
        m = _CACHE_RANGE_RE.search(path.stem)
        # "Today" means JST, not server-local: Render runs UTC, so a UTC
        # midnight boundary would misjudge the trading day by 9 hours.
        if m and m.group(2) == jst_now().strftime("%Y-%m-%d"):
            return age < timedelta(minutes=self._INTRADAY_CACHE_MINUTES)
        return age < timedelta(hours=self._CACHE_EXPIRY_HOURS)

    def _evict_stale_cache(self) -> int:
        """Delete OHLCV cache files older than 7 days.

        Returns:
            Number of files deleted.
        """
        deleted = 0
        cutoff = datetime.now() - timedelta(days=7)
        for f in CACHE_DIR.glob("*.parquet"):
            # Skip fundamentals subdir files
            if f.parent != CACHE_DIR:
                continue
            mtime = datetime.fromtimestamp(f.stat().st_mtime)
            if mtime < cutoff:
                f.unlink(missing_ok=True)
                deleted += 1
        if deleted:
            logger.info("Evicted %d stale cache files", deleted)
        return deleted

    def fetch_ohlcv(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Fetch OHLCV via yfinance with disk caching.

        Args:
            ticker: Raw ticker (e.g. '7203').
            start: Start date 'YYYY-MM-DD'.
            end: Last date to include, 'YYYY-MM-DD'.
            interval: Bar interval.

        Returns:
            OHLCV DataFrame indexed by date.

        Raises:
            ValueError: If returned DataFrame is empty (bad ticker / no data).
        """
        import yfinance as yf

        normalized = self.normalize_ticker(ticker)
        cache = self._cache_path(normalized, start, end, interval)

        if self._is_cache_fresh(cache):
            logger.info("Cache hit: %s", normalized)
            try:
                return pd.read_parquet(cache)
            except Exception:
                # A torn/corrupt parquet must not pin the ticker in a
                # permanent failure loop — freshness says "ok", read fails,
                # and the fetch branch below never runs. Drop it and refetch.
                logger.warning("Corrupt cache %s — refetching", cache.name)
                cache.unlink(missing_ok=True)

        logger.info("Fetching OHLCV: %s [%s -> %s]", normalized, start, end)
        # yfinance excludes ``end`` itself; without the extra day a scan after
        # the close would silently miss today's bar.
        provider_end = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        try:
            with provider_io_slot():
                data = yf.download(
                    normalized, start=start, end=provider_end, interval=interval, progress=False
                )
        except ProviderBusyError:
            raise
        except Exception:
            logger.exception("yfinance download failed for %s", normalized)
            raise

        if data is None or data.empty:
            raise ValueError(f"No data returned for {normalized}")

        # Flatten multi-level columns from newer yfinance versions
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Suspended days yield all-NaN rows; they would poison every
        # downstream consumer (SMA/RSI, NaN prices passed as real prices).
        data = data.dropna(subset=["Close"])
        if data.empty:
            raise ValueError(f"No valid close prices for {normalized}")

        # Atomic write: unique same-directory temp + os.replace. Concurrent
        # writers must never leave a truncated parquet behind.
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache.parent,
                prefix=f".{cache.name}.",
                suffix=".parquet.tmp",
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
            data.to_parquet(temporary_name)
            try:
                Path(temporary_name).chmod(0o600)
            except OSError:
                pass
            os.replace(temporary_name, cache)
            temporary_name = None
        finally:
            if temporary_name:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
        enforce_cache_quota()
        logger.info("Cached %d bars for %s", len(data), normalized)
        return data

    # --- Fundamentals cache (disk + memory) ---

    def _fund_cache_path(self, ticker: str) -> Path:
        safe = ticker.replace("_", "__").replace(".", "_")
        return FUND_CACHE_DIR / f"{safe}.v{FUND_CACHE_VERSION}.json"

    def _read_fund_cache(self, ticker: str) -> dict[str, Any] | None:
        """Read fundamentals from memory, then disk cache."""
        # Memory cache
        with _FUND_CACHE_LOCK:
            if ticker in _fund_cache_mem:
                cached_at, data = _fund_cache_mem[ticker]
                if datetime.now() - cached_at < _FUND_MEM_TTL:
                    _fund_cache_mem.move_to_end(ticker)
                    return data
                _fund_cache_mem.pop(ticker, None)

        # Disk cache
        path = self._fund_cache_path(ticker)
        if path.exists():
            try:
                data = json.loads(path.read_text())
                cached_at = datetime.fromisoformat(data.get("_cached_at", ""))
                if datetime.now() - cached_at < timedelta(hours=self._CACHE_EXPIRY_HOURS):
                    result = {k: v for k, v in data.items() if not k.startswith("_")}
                    with _FUND_CACHE_LOCK:
                        _fund_cache_mem[ticker] = (cached_at, result)
                        _fund_cache_mem.move_to_end(ticker)
                        while len(_fund_cache_mem) > _FUND_MEM_MAX_ENTRIES:
                            _fund_cache_mem.popitem(last=False)
                    return result
            except Exception:
                logger.debug("Fund cache read failed for %s", ticker)

        return None

    def _write_fund_cache(self, ticker: str, data: dict[str, Any]) -> None:
        """Write fundamentals to disk + memory cache.

        Files from older cache versions are removed.
        """
        data_with_ts = {**data, "_cached_at": datetime.now().isoformat()}
        path = self._fund_cache_path(ticker)
        try:
            _atomic_write_text(path, json.dumps(data_with_ts, default=str))
            enforce_cache_quota()
            for old in ("", ".v2"):
                (FUND_CACHE_DIR / f"{ticker.replace('.', '_')}{old}.json").unlink(missing_ok=True)
        except Exception:
            logger.debug("Fund cache write failed for %s", ticker)
        with _FUND_CACHE_LOCK:
            _fund_cache_mem[ticker] = (datetime.now(), data)
            _fund_cache_mem.move_to_end(ticker)
            while len(_fund_cache_mem) > _FUND_MEM_MAX_ENTRIES:
                _fund_cache_mem.popitem(last=False)

    def fetch_fundamentals(self, ticker: str) -> dict[str, Any]:
        """Fetch fundamentals via yfinance .info property (with caching).

        Args:
            ticker: Raw ticker.

        Returns:
            Dict of fundamental metrics. Missing keys -> None.
        """
        import yfinance as yf

        normalized = self.normalize_ticker(ticker)

        # Check cache first
        cached = self._read_fund_cache(normalized)
        if cached is not None:
            logger.info("Fundamentals cache hit: %s", normalized)
            return cached

        logger.info("Fetching fundamentals: %s", normalized)
        try:
            with provider_io_slot():
                ticker_obj = yf.Ticker(normalized)
                info = ticker_obj.info
        except ProviderBusyError:
            raise
        except Exception:
            logger.exception("yfinance info failed for %s", normalized)
            info = None

        if info is None:
            result = {k: None for k in ("pe", "pb", "roe", "eps", "dividend_yield", "market_cap", "sector", "industry")}
        else:
            # Yahoo reports this one ratio in percent (2.82), unlike ROE (0.116)
            dividend_pct = info.get("dividendYield")
            result = {
                "pe": info.get("trailingPE"),
                "pb": info.get("priceToBook"),
                "roe": info.get("returnOnEquity"),
                "eps": info.get("trailingEps"),
                "dividend_yield": None if dividend_pct is None else dividend_pct / 100,
                "market_cap": info.get("marketCap"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
            }

        if info is not None:
            # Only cache successes — caching an all-None result would pin the
            # failure for 24h and keep a stock invisible to the screener.
            self._write_fund_cache(normalized, result)
        return result

    def fetch_batch_fundamentals(self, tickers: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch fundamentals for multiple tickers in parallel (uses cache).

        Args:
            tickers: List of raw ticker strings.

        Returns:
            Dict mapping raw ticker -> fundamentals dict.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results: dict[str, dict[str, Any]] = {}
        self.last_batch_errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(self.fetch_fundamentals, t): t for t in tickers}
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    value = future.result()
                    results[ticker] = value
                    if value and all(item is None for item in value.values()):
                        self.last_batch_errors[ticker] = "data unavailable"
                except ProviderBusyError:
                    raise
                except Exception:
                    logger.exception("Batch fetch failed for %s", ticker)
                    self.last_batch_errors[ticker] = "data unavailable"
                    results[ticker] = {k: None for k in ("pe", "pb", "roe", "eps", "dividend_yield", "market_cap", "sector", "industry")}
        return results
