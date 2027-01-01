"""Leaf against local OpenAI-compatible servers (Ollama, llama.cpp)."""

import threading
import time
from types import SimpleNamespace

import pytest

from frognano.config import ModelConfig
from frognano.harness.leaf import agent as agent_module
from frognano.harness.leaf.agent import (
    LeafAgent,
    LeafConfig,
    OpenAIChatClient,
    _history_for_endpoint,
    _is_context_overflow,
    _message_dict,
)


@pytest.fixture(autouse=True)
def _no_tokenizer_download(monkeypatch) -> None:
    monkeypatch.setattr(agent_module, "_count_message_tokens", lambda *args: 1)


class Environment:
    def __init__(self) -> None:
        self.calls = []

    def instruction(self) -> str:
        return "Fix the failing test."

    def execute(self, name, arguments) -> str:
        self.calls.append((name, arguments))
        return "ok"

    def patch(self) -> str:
        return "diff --git a/file.py b/file.py"


def _response(*, content=None, tool_calls=(), **message_fields):
    message = SimpleNamespace(
        content=content, tool_calls=list(tool_calls), **message_fields
    )
    choice = SimpleNamespace(message=message, finish_reason=None)
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(total_tokens=10))


def _tool_call():
    function = SimpleNamespace(name="Read", arguments='{"file_path": "a.py"}')
    return SimpleNamespace(id="call-1", function=function)


def _config(**overrides) -> LeafConfig:
    values = {
        "model": "model",
        "base_url": "http://model/v1",
        "api_key": "test",
        "max_steps": 4,
    }
    values.update(overrides)
    return LeafConfig(**values)


class ScriptedClient:
    def __init__(self, responses, on_call=None) -> None:
        self.responses = iter(responses)
        self.on_call = on_call
        self.sent = []
        self.last_queue_wait_sec = 0.0

    def complete(self, messages, *, tools):
        self.sent.append([dict(message) for message in messages])
        if self.on_call is not None:
            self.on_call(self)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


# Thinking field -------------------------------------------------------------


def test_ollama_reasoning_field_is_recorded_as_reasoning_content() -> None:
    message = SimpleNamespace(content="", tool_calls=None, reasoning="I think.")

    assert _message_dict(message)["reasoning_content"] == "I think."


def test_reasoning_in_sdk_model_extra_is_recorded() -> None:
    message = SimpleNamespace(
        content="", tool_calls=None, model_extra={"reasoning": "Extra thought."}
    )

    assert _message_dict(message)["reasoning_content"] == "Extra thought."


def test_sglang_reasoning_content_still_wins() -> None:
    message = SimpleNamespace(
        content="",
        tool_calls=None,
        reasoning_content="SGLang thought.",
        reasoning="Other thought.",
    )

    result = _message_dict(message)

    assert result["reasoning_content"] == "SGLang thought."
    assert "reasoning" not in result


def test_default_history_is_sent_unchanged() -> None:
    messages = [{"role": "assistant", "content": "", "reasoning_content": "x"}]

    assert _history_for_endpoint(messages, "reasoning_content") is messages


def test_history_can_send_thinking_under_ollama_field() -> None:
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "reasoning_content": "x"},
    ]

    converted = _history_for_endpoint(messages, "reasoning")

    assert converted[1] == {"role": "assistant", "content": "", "reasoning": "x"}
    # The recorded trajectory keeps the canonical field.
    assert messages[1]["reasoning_content"] == "x"


def test_openai_client_sends_configured_reasoning_field() -> None:
    client = OpenAIChatClient(_config(reasoning_history_field="reasoning"))
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return _response(content="Done.")

    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    client.complete(
        [{"role": "assistant", "content": "", "reasoning_content": "x"}],
        tools=[{"type": "function"}],
    )

    assert sent["messages"] == [{"role": "assistant", "content": "", "reasoning": "x"}]


def test_openai_client_rejects_unknown_reasoning_field() -> None:
    with pytest.raises(ValueError, match="reasoning_history_field"):
        OpenAIChatClient(_config(reasoning_history_field="thinking"))


def test_thinking_from_ollama_is_sent_back_on_the_next_turn() -> None:
    client = ScriptedClient(
        [
            _response(tool_calls=[_tool_call()], reasoning="Read a.py first."),
            _response(content="Done."),
        ]
    )

    trajectory = LeafAgent(_config(), client=client).run(
        Environment(), instance_id="task", seed=0
    )

    assert trajectory["exit_reason"] == "agent"
    assert client.sent[1][2]["reasoning_content"] == "Read a.py first."


# Context overflow -----------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        # Ollama /v1 (HTTP 400).
        "Error code: 400 - the prompt is longer than the context length",
        # llama.cpp server (exceed_context_size_error).
        "Error code: 400 - {'error': {'code': 400, 'message': 'the request "
        "exceeds the available context size, try increasing it', "
        "'type': 'exceed_context_size_error'}}",
    ],
)
def test_local_server_context_rejection_ends_as_context_limit(message) -> None:
    assert _is_context_overflow(ValueError(message))
    client = ScriptedClient([_response(tool_calls=[_tool_call()]), ValueError(message)])

    trajectory = LeafAgent(_config(), client=client).run(
        Environment(), instance_id="task", seed=0
    )

    assert trajectory["exit_reason"] == "max_context_len"
    assert trajectory["error"] is None


def test_unrelated_bad_request_is_still_a_query_error() -> None:
    assert not _is_context_overflow(ValueError("Error code: 400 - invalid tool"))


# Queue wait and the agent time budget ---------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def _patch_clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(
        agent_module, "time", SimpleNamespace(monotonic=clock.monotonic)
    )
    return clock


def test_time_waiting_for_a_request_slot_is_not_charged(monkeypatch) -> None:
    clock = _patch_clock(monkeypatch)

    def queued(client) -> None:
        clock.now += 90
        client.last_queue_wait_sec = 90.0

    client = ScriptedClient(
        [_response(tool_calls=[_tool_call()]), _response(content="Done.")],
        on_call=queued,
    )

    trajectory = LeafAgent(_config(max_total_time_sec=60), client=client).run(
        Environment(), instance_id="task", seed=0
    )

    assert trajectory["exit_reason"] == "agent"
    assert trajectory["queue_wait_sec"] == pytest.approx(180.0)


def test_time_spent_generating_is_still_charged(monkeypatch) -> None:
    clock = _patch_clock(monkeypatch)

    def slow(client) -> None:
        clock.now += 90
        client.last_queue_wait_sec = 0.0

    client = ScriptedClient(
        [_response(tool_calls=[_tool_call()]), _response(content="Done.")],
        on_call=slow,
    )

    trajectory = LeafAgent(_config(max_total_time_sec=60), client=client).run(
        Environment(), instance_id="task", seed=0
    )

    assert trajectory["exit_reason"] == "max_time"
    assert trajectory["queue_wait_sec"] == 0.0


def test_request_slots_cap_requests_in_flight_across_clients() -> None:
    config = _config(base_url="http://slots-test/v1", max_concurrent_requests=2)
    active = 0
    peak = 0
    lock = threading.Lock()

    def create(**kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return _response(content="Done.")

    clients = []
    for _ in range(6):
        client = OpenAIChatClient(config)
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        clients.append(client)
    threads = [
        threading.Thread(
            target=client.complete,
            args=([{"role": "user", "content": "x"}],),
            kwargs={"tools": [{"type": "function"}]},
        )
        for client in clients
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak == 2
    assert max(client.last_queue_wait_sec for client in clients) > 0.04


def test_uncapped_client_reports_no_queue_wait() -> None:
    client = OpenAIChatClient(_config())
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: _response())
        )
    )

    client.complete([{"role": "user", "content": "x"}], tools=[{}])

    assert client.last_queue_wait_sec == 0.0


def test_openai_client_rejects_non_positive_request_cap() -> None:
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        OpenAIChatClient(_config(max_concurrent_requests=0))


# Configuration ----------------------------------------------------------------


def test_model_config_reads_local_server_settings() -> None:
    config = ModelConfig.from_dict(
        {
            "name": "frognano",
            "base_url": "http://127.0.0.1:11434/v1",
            "reasoning_history_field": "reasoning",
            "max_concurrent_requests": "2",
        }
    )

    assert config.reasoning_history_field == "reasoning"
    assert config.max_concurrent_requests == 2


def test_model_config_defaults_keep_published_protocol() -> None:
    config = ModelConfig.from_dict({"name": "m", "base_url": "http://m/v1"})

    assert config.reasoning_history_field == "reasoning_content"
    assert config.max_concurrent_requests is None


@pytest.mark.parametrize(
    "values, message",
    [
        ({"reasoning_history_field": "thinking"}, "reasoning_history_field"),
        ({"max_concurrent_requests": 0}, "max_concurrent_requests"),
    ],
)
def test_model_config_rejects_invalid_local_server_settings(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_dict({"name": "m", "base_url": "http://m/v1", **values})
