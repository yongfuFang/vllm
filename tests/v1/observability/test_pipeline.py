# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.observability.integration import ObservabilityIntegration
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
)
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.outputs import IterStats
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

pytestmark = pytest.mark.cpu_test


def _make_input_processor(trace_logprobs: int | None) -> InputProcessor:
    processor = InputProcessor.__new__(InputProcessor)
    processor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            local_engines_only=False,
        )
    )
    processor.model_config = SimpleNamespace(max_model_len=32)
    processor.observability_config = SimpleNamespace(trace_logprobs=trace_logprobs)
    processor.generation_config_fields = {}
    processor.renderer = SimpleNamespace(
        tokenizer=None,
        get_eos_token_id=lambda: None,
    )
    processor.supports_mm_inputs = False
    processor.mm_encoder_cache_size = 0
    processor.skip_prompt_length_check = False
    processor._validate_params = lambda *_args: None
    processor._validate_lora = lambda *_args: None
    processor._validate_model_inputs = lambda *_args: None
    return processor


def test_input_processor_propagates_metrics_and_increases_logprobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = _make_input_processor(trace_logprobs=4)
    monkeypatch.setattr(
        "vllm.v1.engine.input_processor.current_platform.validate_request",
        lambda *_args: None,
    )
    monkeypatch.setattr("vllm.v1.engine.input_processor.time.time", lambda: 456.0)
    original_params = SamplingParams(max_tokens=2, logprobs=1, detokenize=False)
    metrics: dict[str, object] = {"api_server_arrival_time": 123.0}

    request = processor.process_inputs(
        request_id="internal-request",
        prompt={"type": "tokens", "prompt_token_ids": [11, 12]},
        params=original_params,
        supported_tasks=("generate",),
        arrival_time=124.0,
        trace_headers={"traceparent": "parent"},
        metrics=metrics,
    )

    assert original_params.logprobs == 1
    assert request.sampling_params is not original_params
    assert request.sampling_params is not None
    assert request.sampling_params.logprobs == 4
    assert request.metrics == {
        "api_server_arrival_time": 123.0,
        "process_input_finish_time": 456.0,
    }
    assert request.trace_headers == {"traceparent": "parent"}


def test_engine_messages_preserve_observability_data_across_msgpack() -> None:
    request = EngineCoreRequest(
        request_id="internal-request",
        prompt_token_ids=[11, 12],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=2, detokenize=False),
        pooling_params=None,
        arrival_time=124.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        trace_headers={"traceparent": "parent"},
        metrics={"api_server_arrival_time": 123.0},
    )
    request_round_trip = MsgpackDecoder(EngineCoreRequest).decode(
        MsgpackEncoder().encode(request)
    )
    assert request_round_trip.metrics == request.metrics
    assert request_round_trip.trace_headers == request.trace_headers

    output = EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(
                request_id="internal-request",
                new_token_ids=[21],
                events=[
                    EngineCoreEvent(
                        EngineCoreEventType.SCHEDULED,
                        timestamp=10.0,
                        wall_clock_timestamp=20.0,
                        attributes={"source": "scheduler"},
                    )
                ],
                trace_headers={"traceparent": "parent"},
                iter_stats=IterStats(
                    iter_batch_size=2,
                    iter_waiting_size=1,
                    iter_total_tokens_count=8,
                    token_scheduled_time=1000,
                    token_output_time=1012,
                    num_cached_tokens=3,
                ),
            )
        ]
    )
    output_round_trip = (
        MsgpackDecoder(EngineCoreOutputs)
        .decode(MsgpackEncoder().encode(output))
        .outputs[0]
    )

    assert output_round_trip.trace_headers == {"traceparent": "parent"}
    assert output_round_trip.events is not None
    assert output_round_trip.events[0].attributes == {"source": "scheduler"}
    assert output_round_trip.iter_stats == output.outputs[0].iter_stats


def test_output_processor_restores_metrics_headers_and_observable_context() -> None:
    integration = ObservabilityIntegration(
        config=SimpleNamespace(token_level_profiling=True, trace_logprobs=3),
        tracer=None,
    )
    processor = OutputProcessor(
        tokenizer=None,
        log_stats=True,
        tracing_enabled=True,
        observability_integration=integration,
    )
    request = EngineCoreRequest(
        request_id="internal-request",
        external_req_id="external-request",
        prompt_token_ids=[11, 12],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=2, detokenize=False),
        pooling_params=None,
        arrival_time=124.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        metrics={
            "api_server_arrival_time": 123.0,
            "process_input_finish_time": 123.5,
            "mm_load_start_ts": 123.1,
            "mm_load_end_ts": 123.2,
        },
    )
    headers = {"traceparent": "parent", "SOFA-TraceId": "sofa"}

    processor.add_request(request, prompt=None, trace_headers=headers)
    state = processor.request_states["internal-request"]

    assert state.trace_headers == headers
    assert state.observable_context is not None
    assert state.stats is not None
    assert state.stats.api_server_arrival_time == 123.0
    assert state.stats.process_input_finish_time == 123.5
    assert state.stats.mm_load_start_ts == 123.1
    assert state.stats.mm_load_end_ts == 123.2
