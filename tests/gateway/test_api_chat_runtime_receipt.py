"""A Central chat can attribute a completed authority turn without changing other API surfaces."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.run_turn_runner import TurnRunner
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from tests.gateway.test_api_unknown_resolution import _API_KEYS, _AUTH_HEADERS, _OTHER_AUTH_HEADERS, _runs_client


@pytest.mark.asyncio
@pytest.mark.parametrize('key, expected', [
    ('central_chat:7:agent:2', True),
    ('central_chat:7:agent:2:reset:13', True),
    ('central_chat:7:agent:2/sibling', False),
])
async def test_authority_run_receipts_follow_the_served_model_per_admission(api, owner, key, expected):
    """The wire event, poll and persisted receipt agree after fallback and after a model change."""
    served = [('openai-codex', 'fallback-model'), ('openai-api', 'next-model')]
    invocations = []
    api._api_key = _API_KEYS['owner']
    agent = SimpleNamespace(session_prompt_tokens=0, session_completion_tokens=0)

    def complete(message, *, relay_metadata=None, **kwargs):
        agent.provider, agent.model = served[len(invocations)]
        agent.session_prompt_tokens += 11
        agent.session_completion_tokens += 3
        invocations.append((message, relay_metadata))
        return {'completed': True, 'final_response': 'ack', 'messages': []}

    agent.run_conversation = complete

    async def handle(event):
        turn = TurnRunner(SimpleNamespace(session_authority=None, _consume_pending_native_image_paths=lambda key: []),
                          TurnContext(message=event.text, session_id=event.source.chat_id, session_key='api',
                                      source=event.source))
        result = turn._run_conversation_with_approval(agent, [], None, None, None)
        execution_result.get()['result'] = result
        return result['final_response']

    owner.runner._handle_message = handle
    session = None
    paths = []
    async with _runs_client(api) as client:
        for index, (provider, model) in enumerate(served):
            headers = {**_AUTH_HEADERS, 'X-Hermes-Session-Key': key, 'Idempotency-Key': f'probe-{index}'}
            body = {'input': f'message-{index}', 'model': 'requested-model'}
            if session:
                body['session_id'] = session
            response = await client.post('/v1/runs', json=body, headers=headers)
            assert response.status == 202, await response.text()
            run_id = (await response.json())['run_id']
            path = '/v1/runs/' + run_id
            paths.append(path)
            events = await client.get(path + '/events', headers=headers)
            assert events.status == 200
            frames = await asyncio.wait_for(events.text(), timeout=15)
            completed = next(e for e in (json.loads(line[6:]) for line in frames.splitlines()
                                         if line.startswith('data: {')) if e.get('event') == 'run.completed')
            status = await (await client.get(path, headers=headers)).json()
            assert status['status'] == 'completed' and status['output'] == 'ack'
            assert session is None or session == status['session_id']
            session = status['session_id']
            assert (await client.get(path, headers=_OTHER_AUTH_HEADERS)).status == 404
            retry = await client.post('/v1/runs', json=body, headers=headers)
            assert (await retry.json())['run_id'] == run_id
            for receipt in (completed, status):
                usage = receipt['usage']
                assert usage['input_tokens'] == 11 and usage['output_tokens'] == 3
                if expected:
                    assert usage['runtime'] == {'provider': provider, 'model': model}
                    assert receipt['runtime']['model'] == model and receipt['runtime']['provider'] == provider
                    assert receipt['runtime']['requested']['model'] == 'requested-model'
                    assert usage.get('billing_mode') == ('subscription_included' if index == 0 else None)
                else:
                    assert 'runtime' not in usage and 'billing_mode' not in usage
            api._run_statuses.pop(run_id, None)
        assert invocations == [('message-0', None), ('message-1', None)]
        if expected:
            restored = await (await client.get(paths[0], headers=_AUTH_HEADERS)).json()
            assert restored['usage']['runtime']['model'] == 'fallback-model'
