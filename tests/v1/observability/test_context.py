# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.observability.context import ObservableContext
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
)
from vllm.v1.outputs import IterStats, LogprobsLists

pytestmark = pytest.mark.cpu_test


def test_context_collects_relative_token_timings_and_events() -> None:
    context = ObservableContext.from_new_request(tokenizer=None)
    first_event = EngineCoreEvent(
        EngineCoreEventType.SCHEDULED,
        timestamp=10.0,
        wall_clock_timestamp=20.0,
        attributes={"step": 1},
    )
    context.update_from_output(
        EngineCoreOutput(
            request_id="request",
            new_token_ids=[21, 22],
            events=[first_event],
            iter_stats=IterStats(
                iter_batch_size=3,
                iter_waiting_size=2,
                iter_total_tokens_count=9,
                token_scheduled_time=1000,
                token_output_time=1015,
                num_cached_tokens=4,
            ),
        ),
        delta_text="two tokens",
    )
    context.update_from_output(
        EngineCoreOutput(
            request_id="request",
            new_token_ids=[23],
            iter_stats=IterStats(
                iter_batch_size=2,
                iter_waiting_size=1,
                iter_total_tokens_count=10,
                token_scheduled_time=1020,
                token_output_time=1034,
                num_cached_tokens=99,
            ),
        ),
        delta_text="last",
    )

    assert context.not_empty is True
    assert context.iter_batch_size == [3, 3, 2]
    assert context.iter_waiting_size == [2, 2, 1]
    assert context.iter_total_tokens_count == [9, 9, 10]
    assert context.scheduled_time == [0, 0, 20]
    assert context.token_time == [15, 15, 34]
    assert context.num_cached_tokens == 4
    assert context.candidate_token_ids == [21, 22, 23]
    assert context.candidate_decoded_tokens == ["two tokens", "", "last"]
    assert context.events == [first_event]


def test_context_collects_top_logprobs_without_a_tokenizer() -> None:
    context = ObservableContext.from_new_request(tokenizer=None)
    logprobs = LogprobsLists(
        logprob_token_ids=np.array([[31, 32], [41, 42]]),
        logprobs=np.array([[-0.1, -1.2], [-0.2, -2.3]]),
        sampled_token_ranks=np.array([1, 1]),
    )

    context.update_from_output(
        EngineCoreOutput(
            request_id="request",
            new_token_ids=[31, 41],
            iter_stats=IterStats(
                logprobs_tensors_for_trace=logprobs,
                token_scheduled_time=1000,
                token_output_time=1010,
            ),
        ),
        delta_text="ignored when logprobs are present",
    )

    assert context.candidate_token_ids == [[31, 32], [41, 42]]
    assert context.candidate_decoded_tokens == [[None, None], [None, None]]
    assert context.candidate_token_probs == [[-0.1, -1.2], [-0.2, -2.3]]


def test_context_without_text_or_tokenizer_records_only_the_output_tokens() -> None:
    context = ObservableContext.from_new_request(tokenizer=None)
    context.update_from_output(
        EngineCoreOutput(
            request_id="request",
            new_token_ids=[21, 22],
            iter_stats=IterStats(
                token_scheduled_time=1000,
                token_output_time=1010,
            ),
        ),
        delta_text="",
    )

    assert context.candidate_token_ids == [21, 22]
    assert context.candidate_decoded_tokens == [None, None]


def test_context_keeps_events_from_outputs_without_tokens() -> None:
    context = ObservableContext.from_new_request(tokenizer=None)
    event = EngineCoreEvent(
        EngineCoreEventType.KV_CACHE_TRANSFER_SENDING_FINISHED,
        timestamp=10.0,
        wall_clock_timestamp=20.0,
    )

    context.update_from_output(
        EngineCoreOutput(request_id="request", new_token_ids=[], events=[event]),
        delta_text="",
    )

    assert context.not_empty is False
    assert context.events == [event]
