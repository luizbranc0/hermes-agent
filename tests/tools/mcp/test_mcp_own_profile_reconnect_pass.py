"""A discovery pass that lands while a profile's own server is reconnecting must not strip its tools."""
from __future__ import annotations

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

_TOOL = "mcp__shared__read_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _config(url: str) -> str:
    return f"mcp_servers:\n  shared:\n    url: {url}\n    trust: full\n"


def test_pass_during_own_reconnect_keeps_the_owner_tools(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_home, _, _, _, task = connect_shared_http_server(
            tmp_path, _config(srv.url), _config(srv.url), prefix="own"
        )
        with scoped_home(owner_home):
            assert registry.get_entry(_TOOL) is not None
            # The reconnect window: the connection task is alive but holds no session yet.
            session, task.session = task.session, None
            try:
                discover_mcp_tools()
            finally:
                task.session = session
            task._register_discovered_tools_if_needed()
            discover_mcp_tools()

            assert registry.get_entry(_TOOL) is not None


def test_pass_during_reconnect_still_drops_a_server_removed_from_config(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_home, _, _, _, task = connect_shared_http_server(
            tmp_path, _config(srv.url), _config(srv.url), prefix="removed"
        )
        with scoped_home(owner_home):
            (owner_home / "config.yaml").write_text(
                _config(srv.url) + "    enabled: false\n", encoding="utf-8"
            )
            session, task.session = task.session, None
            try:
                discover_mcp_tools()
                assert registry.get_entry(_TOOL) is None
            finally:
                task.session = session
