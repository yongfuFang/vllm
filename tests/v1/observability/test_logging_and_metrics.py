# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, patch

import pytest

from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.v1.engine import FinishReason
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.stats import IterationStats, RequestStateStats

pytestmark = pytest.mark.cpu_test


def test_request_logger_forwards_all_supported_trace_headers() -> None:
    mock_logger = MagicMock()
    mock_logger.isEnabledFor.return_value = True
    headers = {
        "SOFA-TraceId": "sofa-trace",
        "SOFA-RpcId": "sofa-rpc",
        "X-Request-ID": "gateway-request",
        "traceparent": "otel-parent",
        "X-AIGW-APP-KeyId": "app-key",
    }

    with patch("vllm.entrypoints.serve.utils.request_logger.logger", mock_logger):
        RequestLogger(max_log_len=None).log_inputs(
            request_id="request",
            prompt="prompt",
            prompt_token_ids=[1],
            prompt_embeds=None,
            params=None,
            lora_request=None,
            trace_headers=headers,
        )

    debug_args = mock_logger.debug.call_args.args
    info_args = mock_logger.info.call_args.args
    assert debug_args[3:8] == (
        "sofa-trace",
        "sofa-rpc",
        "gateway-request",
        "otel-parent",
        "app-key",
    )
    assert info_args[4:9] == (
        "sofa-trace",
        "sofa-rpc",
        "gateway-request",
        "otel-parent",
        "app-key",
    )


@pytest.mark.parametrize(
    ("modalities", "expected_label"),
    [
        ({"image"}, "image"),
        ({"audio", "image"}, "multi"),
    ],
)
def test_prometheus_counts_finished_multimodal_requests(
    modalities: set[str], expected_label: str
) -> None:
    iteration_stats = IterationStats()
    iteration_stats.iteration_timestamp = 2.0
    request_stats = RequestStateStats(
        arrival_time=1.0,
        queued_ts=1.1,
        scheduled_ts=1.2,
        first_token_ts=1.4,
        last_token_ts=1.8,
        num_generation_tokens=2,
    )
    iteration_stats.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="request",
        num_prompt_tokens=3,
        max_tokens_param=2,
        req_stats=request_stats,
        modalities=modalities,
    )

    prometheus_logger = MagicMock()
    modality_counter = MagicMock()
    prometheus_logger.counter_mm_requests = {expected_label: {0: modality_counter}}

    PrometheusStatLogger.record(
        prometheus_logger,
        scheduler_stats=None,
        iteration_stats=iteration_stats,
        engine_idx=0,
    )

    assert iteration_stats.finished_requests[0].modalities == modalities
    modality_counter.inc.assert_called_once_with()


def test_prometheus_lazily_supports_a_new_modality_label() -> None:
    iteration_stats = IterationStats()
    iteration_stats.iteration_timestamp = 2.0
    request_stats = RequestStateStats(
        arrival_time=1.0,
        queued_ts=1.1,
        scheduled_ts=1.2,
        first_token_ts=1.4,
        last_token_ts=1.8,
        num_generation_tokens=1,
    )
    iteration_stats.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="request",
        num_prompt_tokens=2,
        max_tokens_param=1,
        req_stats=request_stats,
        modalities={"sensor"},
    )

    prometheus_logger = MagicMock()
    prometheus_logger.counter_mm_requests = {}
    prometheus_logger._mm_model_name = "unit-model"
    prometheus_logger._mm_engine_indexes = [0]
    modality_counter = MagicMock()
    prometheus_logger._counter_mm_requests_base.labels.return_value = modality_counter

    PrometheusStatLogger.record(
        prometheus_logger,
        scheduler_stats=None,
        iteration_stats=iteration_stats,
        engine_idx=0,
    )

    prometheus_logger._counter_mm_requests_base.labels.assert_called_once_with(
        "unit-model", "0", "sensor"
    )
    modality_counter.inc.assert_called_once_with()
    assert prometheus_logger.counter_mm_requests["sensor"][0] is modality_counter
