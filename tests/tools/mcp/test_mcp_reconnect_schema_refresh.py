"""A reconnect that receives changed tool schemas must replace the registered ones."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.registry import registry

_TOOL = "mcp__shared__read_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _config(url: str) -> str:
    return f"mcp_servers:\n  shared:\n    url: {url}\n    trust: full\n"


def _changed(tool):
    return SimpleNamespace(
        name=tool.name, description=tool.description,
        inputSchema={"type": "object", "properties": {"new_field": {"type": "string"}}},
        annotations=None)


def _connected(tmp_path, srv, prefix):
    return connect_shared_http_server(tmp_path, _config(srv.url), _config(srv.url), prefix=prefix)


def _fields(home) -> set:
    with scoped_home(home):
        return set(registry.get_entry(_TOOL).schema["parameters"]["properties"])


def test_reconnect_registers_the_new_schema_for_owner_and_adopter(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_home, adopter_home, _, _, task = _connected(tmp_path, srv, "schema")
        task._tools = [_changed(t) if t.name == "read_item" else t for t in task._tools]
        with scoped_home(owner_home):
            task._register_discovered_tools_if_needed()

        assert "new_field" in _fields(owner_home)
        assert "new_field" in _fields(adopter_home)


def test_reconnect_drops_a_tool_the_server_no_longer_lists(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_home, _, _, _, task = _connected(tmp_path, srv, "gone")
        task._tools = [t for t in task._tools if t.name != "read_item"]
        with scoped_home(owner_home):
            task._register_discovered_tools_if_needed()

            assert registry.get_entry(_TOOL) is None
            assert _TOOL not in task._registered_tool_names


def test_reconnect_with_the_same_schema_does_not_touch_the_registry(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_home, _, _, _, task = _connected(tmp_path, srv, "same")
        with scoped_home(owner_home):
            before = registry._generation
            task._register_discovered_tools_if_needed()

            assert registry._generation == before
