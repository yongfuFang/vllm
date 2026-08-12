# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ObservabilityConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.cpu_test

_OBSERVABILITY_ENV_VARS = (
    "OTLP_TRACES_ENDPOINT",
    "ENABLE_TRACE",
    "TRACE_LOGPROBS",
)


@pytest.fixture(autouse=True)
def clear_observability_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _OBSERVABILITY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("vllm.tracing.is_tracing_available", lambda: True)


def test_enhanced_tracing_requires_an_otlp_endpoint() -> None:
    with pytest.raises(ValueError, match="otlp_traces_endpoint.*not set"):
        ObservabilityConfig(token_level_profiling=True)

    with pytest.raises(ValueError, match="otlp_traces_endpoint.*not set"):
        ObservabilityConfig(trace_logprobs=2)


def test_trace_logprobs_enables_token_level_profiling() -> None:
    config = ObservabilityConfig(
        otlp_traces_endpoint="http://collector.invalid",
        trace_logprobs=4,
    )

    assert config.trace_logprobs == 4
    assert config.token_level_profiling is True


def test_environment_configuration_is_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTLP_TRACES_ENDPOINT", "http://collector.invalid")
    monkeypatch.setenv("ENABLE_TRACE", "1")
    monkeypatch.setenv("TRACE_LOGPROBS", "6")

    config = ObservabilityConfig()

    assert config.otlp_traces_endpoint == "http://collector.invalid"
    assert config.token_level_profiling is True
    assert config.trace_logprobs == 6


def test_cli_flags_and_engine_args_create_the_same_config() -> None:
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed = parser.parse_args(
        [
            "--otlp-traces-endpoint",
            "http://collector.invalid",
            "--token-level-profiling",
            "--trace-logprobs",
            "5",
        ]
    )

    assert parsed.token_level_profiling is True
    assert parsed.trace_logprobs == 5

    engine_args = EngineArgs(
        otlp_traces_endpoint="http://collector.invalid",
        token_level_profiling=True,
        trace_logprobs=5,
    )
    config = engine_args.create_observability_config()
    assert config.token_level_profiling is True
    assert config.trace_logprobs == 5
