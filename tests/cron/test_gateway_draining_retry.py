"""A fire the draining gateway refused (update/restart) submitted nothing: it is re-run.

Recurring jobs take the bounded ladder; a one-shot gets back the dispatch ``claim_dispatch``
consumed. Anything that reached the agent is never re-run.
"""

from datetime import timedelta
from unittest.mock import patch

import pytest

from cron import jobs
import cron.scheduler as sched
from cron import unreachable_retry as ur
from cron.jobs import create_job, get_due_jobs, get_job, update_job
from hermes_cli.gateway_client import GatewayClientError, GatewayUnavailableError
from hermes_time import now as hermes_now

_DRAINING = GatewayUnavailableError("Gateway draining: update_paused", "draining", "update_paused")


class _Dial:
    def __init__(self, exc):
        self.exc = exc

    async def __aenter__(self):
        raise self.exc

    async def __aexit__(self, *args):
        return False


def _fire(job_id, exc=_DRAINING, **fields):
    """One scheduled fire whose dial to the gateway raises *exc*, through the real tick body."""
    if fields:
        update_job(job_id, fields)
    due = hermes_now() - timedelta(seconds=5)
    stored = jobs.load_jobs()
    for record in stored:
        if record["id"] == job_id:
            record["next_run_at"] = due.isoformat()
            if record.get("unreachable_retry"):
                record["unreachable_retry"]["at"] = record["next_run_at"]
    jobs.save_jobs(stored)
    (job,) = [j for j in get_due_jobs() if j["id"] == job_id]
    with patch("hermes_cli.gateway_client.connect_gateway", lambda *a, **k: _Dial(exc)), \
         patch("gateway.session_cron.owner_for_home", return_value=None):
        sched.run_one_job(job)
    return get_job(job_id)


def _seconds_until(record):
    return (jobs.datetime.fromisoformat(record["next_run_at"]) - hermes_now()).total_seconds()


def test_recurring_job_is_rerun_and_the_rerun_does_not_count_twice():
    job = create_job(prompt="brief", schedule="every 1h", repeat=5, deliver="local")
    after = _fire(job["id"])
    assert after["unreachable_retry"]["cause"] == ur.GATEWAY_DRAINING_CAUSE
    assert 280 < _seconds_until(after) <= 300
    assert after["repeat"]["completed"] == 1
    again = _fire(job["id"])
    assert again["unreachable_retry"]["attempt"] == 2
    assert again["repeat"]["completed"] == 1


def test_oneshot_gets_its_dispatch_back_until_the_ladder_is_exhausted():
    job = create_job(prompt="once", schedule="in 30m", deliver="local")
    for attempt in (1, 2, 3):
        after = _fire(job["id"])
        assert (after["state"], after["enabled"], after["repeat"]["completed"]) == ("scheduled", True, 0)
        assert after["unreachable_retry"]["attempt"] == attempt
    ended = _fire(job["id"])
    assert (ended["state"], ended["enabled"], ended["next_run_at"]) == ("completed", False, None)
    assert ended["last_status"] == "error" and "update_paused" in ended["last_error"]
    assert "unreachable_retry" not in ended


def test_parked_oneshot_retry_survives_a_restart_longer_than_its_grace():
    job = create_job(prompt="once", schedule="in 30m", deliver="local")
    _fire(job["id"])
    later = hermes_now() + timedelta(seconds=300 + 600)
    with patch("cron.jobs._hermes_now", return_value=later):
        assert [j["id"] for j in get_due_jobs()] == [job["id"]]


def test_oneshot_retry_far_too_late_is_retired():
    job = create_job(prompt="once", schedule="in 30m", deliver="local")
    _fire(job["id"])
    later = hermes_now() + timedelta(seconds=300 + ur.ONESHOT_RETRY_MAX_LATE_SECONDS + 60)
    with patch("cron.jobs._hermes_now", return_value=later):
        assert get_due_jobs() == []


@pytest.mark.parametrize("exc", [
    GatewayClientError("Gateway connection failed; no local fallback"),
    GatewayUnavailableError("Gateway inaccessible: x", "inaccessible", "x"),
    RuntimeError("Gateway draining: update_paused"),  # the text alone proves nothing
], ids=["client-error", "other-state", "same-text"])
def test_other_failures_do_not_give_the_oneshot_back(exc):
    job = create_job(prompt="once", schedule="in 30m", deliver="local")
    after = _fire(job["id"], exc)
    assert (after["state"], after["repeat"]["completed"]) == ("completed", 1)


@pytest.mark.parametrize("fields", [
    {"monitor_url": "http://127.0.0.1/x"}, {"manual_run_prompt": "only this run"},
], ids=["monitor", "manual-prompt"])
def test_jobs_a_rerun_cannot_repeat_stay_out(fields):
    flagged = dict(fields, _scheduled_instant="2026-01-01T00:00:00+00:00")
    ur.flag_gateway_draining(flagged, _DRAINING)
    assert "_gateway_draining" not in flagged
    ur.flag_gateway_draining(manual := {}, _DRAINING)  # no scheduled instant: a manual run
    assert manual == {}


def test_agent_that_already_ran_is_not_rerun():
    """The dial succeeds and the submit is answered with a drain: the owner may have it."""
    job = create_job(prompt="once", schedule="in 30m", deliver="local")

    class _Client:
        async def rpc(self, op, **data):
            raise _DRAINING

    class _Attached(_Dial):
        async def __aenter__(self):
            return _Client()

    update_job(job["id"], {})
    stored = jobs.load_jobs()
    stored[0]["next_run_at"] = (hermes_now() - timedelta(seconds=5)).isoformat()
    jobs.save_jobs(stored)
    (due,) = get_due_jobs()
    with patch("hermes_cli.gateway_client.connect_gateway", lambda *a, **k: _Attached(None)), \
         patch("gateway.session_cron.owner_for_home", return_value=None):
        sched.run_one_job(due)
    after = get_job(job["id"])
    assert "unreachable_retry" not in after
    assert after["state"] == "paused"
