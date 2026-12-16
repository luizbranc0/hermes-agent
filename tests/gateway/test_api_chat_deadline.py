"""Synthetic Central chat turn, including replay, user text, tool completion and another turn."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as wire
from gateway.run_turn_runner import TurnRunner
from gateway.session_api_turn import api_settings
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from tests.gateway.test_api_unknown_resolution import _API_KEYS, _AUTH_HEADERS, _runs_client


@pytest.mark.asyncio
@pytest.mark.parametrize("key,central", [
    ("central_chat:7:agent:2", True), ("central_chat:7:agent:2:reset:3", True),
    ("central_chat:7:agent:2/sibling", False),
])
async def test_central_deadline_is_wire_only_and_changes_after_tool(api, owner, key, central, monkeypatch):
    api._api_key = _API_KEYS['owner']
    agent = SimpleNamespace(provider="openai-codex", model="model", session_prompt_tokens=0, session_completion_tokens=0)
    seen, prompts, calls = [], [], []
    deadline = 1800000000000
    marker = f"[[central_chat_deadline_ms={deadline}]]"
    instructions = marker + "\nStable instructions"
    monkeypatch.setattr(wire, "_build_api_kwargs_for_mode", lambda _, messages, __: {"messages": messages})

    def complete(message, **kwargs):
        calls.append(message)
        rows = [{"role": "system", "content": prompts[-1]}, {"role": "user", "content": message}]
        for remaining in (700, 105, -5):
            old = json.dumps(rows)
            with monkeypatch.context() as local:
                local.setattr(wire, "time", SimpleNamespace(time=lambda: deadline / 1000 - remaining))
                outbound = wire.build_api_kwargs(agent, rows)["messages"]
            assert json.dumps(rows) == old
            assert outbound[:len(rows)] == rows
            seen.append(outbound[len(rows):])
            rows.extend([{"role": "assistant", "content": ""}, {"role": "tool", "content": "ok"}])
        return {"completed": True, "final_response": "ack", "messages": []}

    agent.run_conversation = complete

    async def handle(event):
        runner = SimpleNamespace(session_authority=None, _consume_pending_native_image_paths=lambda key: [])
        turn = TurnRunner(runner, TurnContext(message=event.text, session_id=event.source.chat_id,
                                              session_key="api", source=event.source))
        prompts.append(turn._combined_ephemeral_prompt())
        result = turn._run_conversation_with_approval(agent, [], None, None, None)
        execution_result.get()["result"] = result
        return result["final_response"]

    owner.runner._handle_message = handle
    session = None
    async with _runs_client(api) as client:
        for idx in range(2):
            headers = {**_AUTH_HEADERS, "X-Hermes-Session-Key": key, "Idempotency-Key": f"case-{idx}"}
            body = {"input": marker, "instructions": "second" if idx else instructions}
            if session:
                body["session_id"] = session
            response = await client.post("/v1/runs", json=body, headers=headers)
            assert response.status == 202
            run_id = (await response.json())["run_id"]
            path = "/v1/runs/" + run_id
            events = await client.get(path + "/events", headers=headers)
            await asyncio.wait_for(events.text(), timeout=15)
            receipt = await (await client.get(path, headers=headers)).json()
            assert receipt["status"] == "completed" and (receipt["usage"].get("runtime") is not None) == central
            session = receipt["session_id"]
            assert prompts[-1] == api_settings(owner, SimpleNamespace(session_id=session))["ephemeral_system_prompt"]
            assert (await (await client.post("/v1/runs", json=body, headers=headers)).json())["run_id"] == run_id
            assert getattr(agent, "_central_chat_deadline_ms", None) is None
    assert calls == [marker, marker]
    assert prompts == ["Stable instructions" if central else instructions, "second"]
    if central:
        for suffix, remaining in zip(seen[:3], (700, 105, 0)):
            assert len(suffix) == 1 and f"{remaining} s" in suffix[0]["content"]
    else:
        assert seen[:3] == [[], [], []]
    assert seen[3:] == [[], [], []]


@pytest.mark.parametrize("provider,model,mode", [
    ("openai-codex", "gpt-6.3-astra", "codex_responses"),
    ("anthropic", "claude-opus-5-5", "anthropic_messages"),
    ("litellm-lan", "test", "chat_completions"),
])
def test_deadline_after_tool_preserves_native_replay(provider, model, mode, tmp_path, monkeypatch):
    """Construct transport payloads without a request to any provider."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("{}\n")
    (tmp_path / ".env").write_text("")
    from run_agent import AIAgent
    codex = mode == "codex_responses"
    endpoint = "https://chatgpt.com/backend-api/codex" if codex else "http://localhost:4000/v1"
    agent = AIAgent(model=model, provider=provider, api_key="dummy", base_url=endpoint, quiet_mode=True,
                    skip_context_files=True, skip_memory=True, session_id="synthetic", platform="api_server")
    agent.api_mode = mode
    agent._anthropic_base_url = endpoint
    rows = [{"role": "system", "content": "Stable instructions"}, {"role": "user", "content": "synthetic input"}]
    for after_tool in (False, True):
        if after_tool:
            call = {"id": "call_1", "type": "function", "function": {"name": "test", "arguments": "{}"}}
            rows.extend([{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "synthetic output"}])
        before = json.dumps(rows)
        agent._central_chat_deadline_ms = None
        original = agent._build_api_kwargs(rows)
        agent._central_chat_deadline_ms = 1800000000000
        modified = agent._build_api_kwargs(rows)
        assert json.dumps(rows) == before
        for key in ("prompt_cache_key", "instructions", "system"):
            assert modified.get(key) == original.get(key)
        sent = modified["input" if codex else "messages"]
        serialized = json.dumps(sent, ensure_ascii=False)
        assert serialized.count("[Aviso automático da Central]") == 1 and "synthetic input" in serialized
        if after_tool:
            assert "synthetic output" in serialized
        if codex:
            assert sent[:-1] == original["input"] and sent[-1]["role"] == "developer"
            agent._get_transport().preflight_kwargs(modified, allow_stream=False)
        elif mode == "anthropic_messages":
            assert len(sent) == len(original["messages"])
            assert sent[-1]["content"][0]["type"] == ("tool_result" if after_tool else "text")
        else:
            assert sent[:-1] == original["messages"]
