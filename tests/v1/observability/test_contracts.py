# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cross-version contracts for the internal enhanced observability patch.

These tests intentionally fail when upstream moves or renames an integration
point.  A failure is a prompt to adapt the cherry-pick to the new vLLM API,
instead of silently losing metrics or tracing.
"""

import ast
import inspect
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from vllm.config import ObservabilityConfig
from vllm.engine.protocol import EngineClient
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestState
from vllm.v1.metrics.stats import RequestStateStats
from vllm.v1.outputs import IterStats, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

REPO_ROOT = Path(__file__).resolve().parents[3]


def _parameter_names(callable_obj: Callable[..., Any]) -> set[str]:
    return set(inspect.signature(callable_obj).parameters)


def test_cross_version_runtime_interface_contract() -> None:
    """Pin every runtime boundary crossed by observability data."""
    assert {"token_level_profiling", "trace_logprobs"} <= {
        field.name for field in fields(ObservabilityConfig)
    }

    assert "metrics" in _parameter_names(EngineClient.generate)
    assert "metrics" in _parameter_names(AsyncLLM.generate)
    assert "metrics" in _parameter_names(AsyncLLM.add_request)
    assert "metrics" in _parameter_names(InputProcessor.process_inputs)

    assert "observability_integration" in _parameter_names(OutputProcessor.__init__)
    assert "trace_headers" in _parameter_names(OutputProcessor.add_request)
    assert "trace_headers" in _parameter_names(RequestState.from_new_request)
    assert {"metrics", "trace_headers"} <= _parameter_names(RequestState.__init__)

    assert {"metrics", "trace_headers"} <= set(EngineCoreRequest.__struct_fields__)
    assert {"events", "iter_stats", "trace_headers"} <= set(
        EngineCoreOutput.__struct_fields__
    )
    assert "scheduled_at" in {field.name for field in fields(SchedulerOutput)}
    assert {
        "iter_batch_size",
        "iter_waiting_size",
        "iter_total_tokens_count",
        "token_scheduled_time",
        "token_output_time",
        "num_cached_tokens",
        "logprobs_tensors_for_trace",
    } <= {field.name for field in fields(IterStats)}
    assert {
        "api_server_arrival_time",
        "process_input_finish_time",
        "mm_load_start_ts",
        "mm_load_end_ts",
        "output_token_queued_latency",
        "output_token_process_latency",
    } <= {field.name for field in fields(RequestStateStats)}


def _method_ast(relative_path: str, class_name: str, method_name: str) -> ast.AST:
    tree = ast.parse((REPO_ROOT / relative_path).read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if (
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == method_name
                ):
                    return item
    raise AssertionError(
        f"Could not find {class_name}.{method_name} in {relative_path}"
    )


def _call_keywords(method: ast.AST, called_attribute: str) -> list[set[str]]:
    calls = []
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == called_attribute
        ):
            calls.append({kw.arg for kw in node.keywords if kw.arg is not None})
    return calls


def _constructor_keywords(method: ast.AST, constructor_name: str) -> list[set[str]]:
    return [
        {kw.arg for kw in node.keywords if kw.arg is not None}
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == constructor_name
    ]


def _dict_assignment_keys(method: ast.AST, variable_name: str) -> set[str]:
    for node in ast.walk(method):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
            node.value, ast.Dict
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id == variable_name
                for target in targets
            ):
                return {
                    key.value
                    for key in node.value.keys
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)
                }
    raise AssertionError(f"Could not find dict assignment for {variable_name}")


@pytest.mark.parametrize(
    ("relative_path", "class_name", "method_name", "metric_keys"),
    [
        (
            "vllm/entrypoints/openai/chat_completion/serving.py",
            "OpenAIServingChat",
            "_create_chat_completion",
            {"api_server_arrival_time", "mm_load_start_ts", "mm_load_end_ts"},
        ),
        (
            "vllm/entrypoints/openai/completion/serving.py",
            "OpenAIServingCompletion",
            "_create_completion",
            {"api_server_arrival_time"},
        ),
    ],
)
def test_openai_entrypoint_propagation_contract(
    relative_path: str,
    class_name: str,
    method_name: str,
    metric_keys: set[str],
) -> None:
    """Guard the two API call sites without constructing a model-backed server."""
    method = _method_ast(relative_path, class_name, method_name)

    assert metric_keys <= _dict_assignment_keys(method, "metrics")
    assert any(
        {"metrics", "trace_headers"} <= keywords
        for keywords in _call_keywords(method, "generate")
    )
    assert any(
        "trace_headers" in keywords
        for keywords in _call_keywords(method, "_log_inputs")
    )


def test_scheduler_produces_observability_payload_contract() -> None:
    """Detect a scheduler rebase that leaves the payload fields unpopulated."""
    path = "vllm/v1/core/sched/scheduler.py"
    schedule = _method_ast(path, "Scheduler", "schedule")
    update = _method_ast(path, "Scheduler", "update_from_output")

    assert any(
        "scheduled_at" in keywords
        for keywords in _constructor_keywords(schedule, "SchedulerOutput")
    )
    assert any(
        {
            "logprobs_tensors_for_trace",
            "iter_batch_size",
            "iter_waiting_size",
            "iter_total_tokens_count",
            "token_scheduled_time",
            "token_output_time",
            "num_cached_tokens",
        }
        <= keywords
        for keywords in _constructor_keywords(update, "IterStats")
    )
    assert any(
        {"events", "trace_headers", "iter_stats"} <= keywords
        for keywords in _constructor_keywords(update, "EngineCoreOutput")
    )


def test_scheduler_uses_finalized_prefill_stats_for_observability() -> None:
    """Exercise the real producer path without constructing a model."""
    scheduler = object.__new__(Scheduler)
    request = Request(
        request_id="observability-request",
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        sampling_params=SamplingParams(ignore_eos=True, max_tokens=4),
        pooling_params=None,
    )
    request.status = RequestStatus.RUNNING
    request.num_in_flight_tokens = 1
    prefill_stats = request.prefill_stats
    assert prefill_stats is not None
    prefill_stats.set(
        num_prompt_tokens=6,
        num_local_cached_tokens=2,
        num_external_cached_tokens=1,
    )

    scheduler.perf_metrics = None
    scheduler.connector = None
    scheduler.structured_output_manager = Mock()
    scheduler.structured_output_manager.should_advance.return_value = False
    scheduler.requests = {request.request_id: request}
    scheduler.running = [request]
    scheduler.waiting = []
    scheduler.kv_cache_manager = Mock()
    scheduler.kv_cache_manager.estimate_cached_tokens.return_value = 4
    scheduler.kv_cache_manager.take_events.return_value = None
    scheduler.kv_event_publisher = Mock()
    scheduler.finished_req_ids_dict = {}
    scheduler.grammar_compile_error_reqs = set()
    scheduler.recompute_kv_load_failures = False
    scheduler.defer_block_free = False
    scheduler.sync_pp_spec = False
    scheduler.enable_return_routed_experts = False
    scheduler.make_stats = Mock(return_value=None)
    scheduler.max_model_len = 128
    scheduler.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(token_level_profiling=True)
    )

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {request.request_id: 1}
    scheduler_output.total_num_scheduled_tokens = 1
    scheduler_output.scheduled_at = 10.0
    model_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        req_id_to_index={request.request_id: 0},
        sampled_token_ids=[[7]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    outputs = scheduler.update_from_output(scheduler_output, model_output)
    output = outputs[request.client_index].outputs[0]

    assert request.prefill_stats is None
    assert output.prefill_stats is prefill_stats
    assert output.prefill_stats.num_cached_tokens == 3
    assert output.prefill_stats.num_cache_creation_tokens == 1
    assert output.iter_stats is not None
    assert output.iter_stats.num_cached_tokens == 3
