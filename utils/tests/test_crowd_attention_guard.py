"""CrowdAttentionGuardMixin with a mocked API: a 7-day reply that ends the day before yesterday."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import http.client
import io
import json
import urllib.error

import pytest

from utils import CrowdAttentionGuardMixin as guard_module
from utils.CrowdAttentionGuardMixin import CrowdAttentionGuardMixin, attention

TODAY = datetime.now(timezone.utc).date()
QUIET = [100, 110, 90, 105, 95, 100]  # median 100


def _series(values, end=TODAY - timedelta(days=2)):
    start = end - timedelta(days=len(values) - 1)
    return [{"date": (start + timedelta(days=i)).isoformat(), "value": v} for i, v in enumerate(values)]


class _Parent:
    answer = True

    def confirm_trade_entry(self, *args, **kwargs):
        return self.answer


@pytest.fixture
def api(monkeypatch):
    """Replaces the HTTP call; set api.series, read api.calls."""
    state = SimpleNamespace(series=_series(QUIET + [400]), calls=[], error=None)

    def fake_get(path, params, key):
        state.calls.append((path, params, key))
        if state.error:
            raise state.error
        if path == "get_crypto_details":
            return {"symbol": params["identifier"], "name": "Bitcoin"}
        return {"series": state.series}

    monkeypatch.setattr(guard_module, "_get", fake_get)
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    monkeypatch.delenv("ASSETFEED_DAYS", raising=False)
    return state


def _strat(guard={}, runmode="dry_run"):
    strat = type("S", (CrowdAttentionGuardMixin, _Parent), {"CROWD_ATTENTION_GUARD": guard})()
    strat.dp = SimpleNamespace(runmode=SimpleNamespace(value=runmode))
    return strat


def _enter(strat, pair="BTC/USDT"):
    return strat.confirm_trade_entry(pair, "limit", 1.0, 100.0, "GTC", None, None, "long")


def test_spike_on_the_latest_arrived_day_refuses_the_entry(api):
    assert _enter(_strat()) is False
    assert api.calls[0] == ("get_crypto_details", {"identifier": "BTC"}, "test-key")
    assert api.calls[1][:2] == (
        "get_chart_data", {"class": "crypto", "identifier": "BTC", "kind": "mentions", "days": 7})


def test_an_ordinary_day_lets_the_entry_through(api):
    api.series = _series(QUIET + [149])
    assert _enter(_strat()) is True


def test_thresholds_are_configurable(api):
    assert _enter(_strat({"spike_ratio": 5.0})) is True
    assert _enter(_strat({"min_mentions": 500})) is True


@pytest.mark.parametrize("guard, runmode", [(None, "dry_run"), ({}, "backtest"), ({}, "hyperopt")])
def test_off_and_backtest_make_no_request(api, guard, runmode):
    assert _enter(_strat(guard, runmode)) is True
    assert api.calls == []


def test_parent_refusal_is_kept_without_a_request(api):
    strat = _strat()
    strat.answer = False
    assert _enter(strat) is False
    assert api.calls == []


def test_one_request_per_coin_while_cached(api):
    strat = _strat()
    _enter(strat)
    _enter(strat, "BTC/USD")
    assert len(api.calls) == 2


def test_failures_let_the_entry_through(api, monkeypatch):
    api.error = OSError("HTTP Error 429")
    strat = _strat()
    assert _enter(strat) is True
    assert _enter(strat) is True
    assert len(api.calls) == 1  # the failure is cached too
    monkeypatch.delenv("ASSETFEED_API_KEY")
    assert _enter(_strat()) is True


def test_days_setting_changes_the_request(api, monkeypatch):
    monkeypatch.setenv("ASSETFEED_DAYS", "30")
    _enter(_strat())
    assert api.calls[1][1]["days"] == 30


def test_an_unknown_days_value_is_explained_and_no_request_is_made(api, monkeypatch, caplog):
    monkeypatch.setenv("ASSETFEED_DAYS", "10")
    assert _enter(_strat()) is True
    assert api.calls == []
    assert "ASSETFEED_DAYS must be one of" in caplog.text


@pytest.mark.parametrize("status, error, message", [
    (401, {"code": "invalid_api_key"}, "did not accept the key"),
    (429, {"code": "too_many_invalid_keys"}, "did not accept the key"),
    (429, {"code": "credits_exhausted"}, "no requests left"),
    (429, {"code": "insufficient_credits"}, "no requests left"),
    (429, {"code": "rate_limited"}, "wait a minute"),
    (403, {"code": "tier_restricted"}, "set ASSETFEED_DAYS to 7"),
    (403, "account_blocked", "did not allow this account"),
])
def test_a_refusal_is_explained(api, caplog, status, error, message):
    body = io.BytesIO(json.dumps({"success": False, "error": error}).encode())
    api.error = urllib.error.HTTPError("https://api.assetfeed.com", status, "refused", {}, body)
    assert _enter(_strat()) is True
    assert message in caplog.text
    assert f"HTTP {status}" in caplog.text
    assert "test-key" not in caplog.text


def test_a_cut_off_error_body_is_still_explained(api, caplog):
    class CutOff(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b"{")

    api.error = urllib.error.HTTPError("https://api.assetfeed.com", 401, "refused", {}, CutOff())
    assert _enter(_strat()) is True
    assert "did not accept the key" in caplog.text


def test_a_cached_spike_is_dropped_once_its_day_is_too_old(api, monkeypatch):
    api.series = _series(QUIET + [400], end=TODAY - timedelta(days=3))
    strat = _strat()
    assert _enter(strat) is False

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr(guard_module, "datetime", Tomorrow)
    assert _enter(strat) is True


def test_the_coin_is_looked_up_once_and_the_series_kept_for_a_day(api, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(guard_module.time, "monotonic", lambda: clock.now)
    strat = _strat()
    _enter(strat)
    clock.now += 23 * 3600
    _enter(strat)
    assert len(api.calls) == 2
    clock.now += 2 * 3600
    _enter(strat)
    assert [c[0] for c in api.calls] == ["get_crypto_details", "get_chart_data", "get_chart_data"]


def test_a_different_coin_in_the_reply_is_not_used(api, monkeypatch):
    monkeypatch.setattr(guard_module, "_get", lambda *a: {"symbol": "XYZ", "name": "Other"})
    assert _enter(_strat()) is True


def test_null_days_are_not_zeros():
    today = date(2030, 1, 9)
    values = [100, None, 100, 100, 100, 100, 160]
    state = attention(_series(values, end=date(2030, 1, 7)), today)
    assert state["usual"] == 100 and state["spike"]
    state = attention(_series(QUIET + [None], end=date(2030, 1, 7)), today)
    assert state["day"] == "2030-01-06" and state["mentions"] == 100


def test_too_little_old_or_unfinished_data_gives_no_answer():
    today = date(2030, 1, 9)
    assert attention(_series([1, 1, 1, 400], end=date(2030, 1, 7)), today) is None
    assert attention(_series(QUIET + [400], end=date(2030, 1, 5)), today) is None
    state = attention(_series(QUIET + [100, 5], end=today), today)  # today's partial count is dropped
    assert state["day"] == "2030-01-08"


def test_command_line_prints_the_verdict(api, capsys):
    assert guard_module.main(["BTC/USDT"]) == 0
    assert "400 mentions, usual 100.0: SPIKE" in capsys.readouterr().out
