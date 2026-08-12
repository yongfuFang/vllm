# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from vllm.observability.context import ObservableContext
from vllm.observability.trace_processor import do_enhanced_tracing
from vllm.tracing import ENHANCED_TRACE_LEVEL, SpanAttributes
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    FinishReason,
)
from vllm.v1.metrics.stats import IterationStats, RequestStateStats

pytestmark = pytest.mark.cpu_test


def _tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def _request_state(context: ObservableContext):
    stats = RequestStateStats(
        api_server_arrival_time=999.9,
        arrival_time=1000.0,
        process_input_finish_time=1000.1,
        queued_ts=10.0,
        scheduled_ts=10.2,
        first_token_ts=10.5,
        last_token_ts=11.0,
        first_token_latency=0.5,
        num_generation_tokens=2,
        output_token_queued_latency=0.03,
        output_token_process_latency=0.04,
    )
    return SimpleNamespace(
        stats=stats,
        prompt_token_ids=[1, 2, 3],
        prompt_embeds=None,
        external_req_id="external-request",
        request_params={
            "top_p": 0.8,
            "top_k": 20,
            "temperature": 0.7,
            "max_tokens": 8,
            "n": 1,
        },
        observable_context=context,
    )


def test_enhanced_trace_emits_json_attributes_timing_and_engine_events() -> None:
    tracer, exporter = _tracer_and_exporter()
    context = ObservableContext.from_new_request(tokenizer=None)
    context.update_from_output(
        EngineCoreOutput(
            request_id="request",
            new_token_ids=[31],
            events=[
                EngineCoreEvent(
                    EngineCoreEventType.KV_CACHE_TRANSFER_RECVING_FINISHED,
                    timestamp=10.0,
                    wall_clock_timestamp=1000.2,
                    attributes={"connector": "unit"},
                )
            ],
            iter_stats=None,
        ),
        delta_text="token",
    )
    # Supply deterministic per-token fields without depending on a tokenizer.
    context.iter_batch_size = [2]
    context.iter_waiting_size = [1]
    context.iter_total_tokens_count = [7]
    context.scheduled_time = [0]
    context.token_time = [12]
    context.num_cached_tokens = 3
    context.candidate_token_ids = [31]
    context.candidate_decoded_tokens = ["token"]
    context.not_empty = True

    iteration_stats = IterationStats()
    iteration_stats.iteration_timestamp = 1001.0
    do_enhanced_tracing(
        tracer=tracer,
        req_state=_request_state(context),
        engine_core_output=EngineCoreOutput(
            request_id="request",
            new_token_ids=[],
            finish_reason=FinishReason.STOP,
        ),
        iteration_stats=iteration_stats,
        trace_headers=None,
    )

    (span,) = exporter.get_finished_spans()
    attributes = span.attributes
    assert attributes[SpanAttributes.GEN_AI_REQUEST_TRACE_LEVEL] == ENHANCED_TRACE_LEVEL
    assert isinstance(
        attributes[SpanAttributes.GEN_AI_RESPONSE_PER_TOKEN_CANDIDATE_TOKEN_IDS],
        str,
    )
    assert json.loads(
        attributes[SpanAttributes.GEN_AI_RESPONSE_PER_TOKEN_CANDIDATE_TOKEN_IDS]
    ) == [31]
    assert json.loads(
        attributes[SpanAttributes.GEN_AI_ITERATION_PER_TOKEN_BATCH_SIZE]
    ) == [2]
    assert json.loads(
        attributes[SpanAttributes.GEN_AI_LATENCY_PER_TOKEN_GENERATION_TIME]
    ) == [12]
    assert attributes[SpanAttributes.GEN_AI_ITERATION_PER_TOKEN_CACHED_TOKENS] == 3
    assert attributes[
        SpanAttributes.ALIPAY_LATENCY_TIME_IN_API_SERVER
    ] == pytest.approx(0.1)
    assert attributes[
        SpanAttributes.ALIPAY_LATENCY_TIME_IN_INPUT_PROCESSING
    ] == pytest.approx(0.1)
    assert attributes[SpanAttributes.GEN_AI_LATENCY_E2E] == pytest.approx(1.0)
    assert span.status.status_code is StatusCode.OK
    assert [(event.name, event.attributes) for event in span.events] == [
        ("kv_cache_transfer_recving_finished", {"connector": "unit"})
    ]


def test_abort_trace_uses_supplied_parent_context_and_records_error() -> None:
    tracer, exporter = _tracer_and_exporter()
    context = ObservableContext.from_new_request(tokenizer=None)
    headers = {
        "traceparent": ("00-00000000000000000000000000000001-0000000000000002-01")
    }

    do_enhanced_tracing(
        tracer=tracer,
        req_state=_request_state(context),
        engine_core_output=None,
        iteration_stats=None,
        trace_headers=headers,
        error=RuntimeError("request aborted"),
    )

    (span,) = exporter.get_finished_spans()
    assert span.parent is not None
    assert span.parent.trace_id == 1
    assert span.parent.span_id == 2
    assert span.status.status_code is StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)
    assert json.loads(
        span.attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON]
    ) == [str(FinishReason.ABORT)]
