# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.sampling_params import RepetitionDetectionParams, SamplingParams
from vllm.v1.core.rolling_hash import check_rolling_hash_repetition
from vllm.v1.core.sched.utils import check_sequence_repetition, check_stop
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "window,threshold,tokens,expected",
    [
        (2, 2, [1, 2, 9, 1, 2], 5),
        (2, 3, [7, 7, 7, 7, 8], 4),
        (1, 3, [7, 8, 7, 9, 7], 5),
        (2, 2, [1, 132, 999, 2, 1], None),
        (2, 2, [1, 132, 999, 2, 1, 1, 132], 7),
    ],
)
def test_rolling_hash_counts_exact_windows(window, threshold, tokens, expected):
    from vllm.v1.core.rolling_hash import RollingHashDetector

    for split in range(len(tokens) + 1):
        detector = RollingHashDetector(window, threshold, start_index=0)
        first_span = detector.update(tokens[:split])
        span = detector.update(tokens)
        assert span == expected
        assert first_span in (None, expected)
        assert detector.update(tokens) == expected


def test_rolling_hash_span_excludes_prefix_and_includes_gaps():
    from vllm.v1.core.rolling_hash import RollingHashDetector

    detector = RollingHashDetector(2, 2, start_index=2)
    tokens = [90, 91, 9, 1, 2, 8, 1, 2]
    assert detector.update(tokens[:-1]) is None
    assert detector.update(tokens) == 5
    assert detector.update(tokens + [1, 2]) == 5


def test_rolling_hash_tracks_windows_beyond_collision_index_threshold():
    from vllm.v1.core.rolling_hash import RollingHashDetector

    detector = RollingHashDetector(2, 2, start_index=0)
    # All nine target windows hash to 2000; none may be ignored or conflated.
    tokens = [
        token
        for index in range(9)
        for token in (index, 2000 - 131 * index, 3000 + index)
    ]
    assert detector.update(tokens) is None
    assert detector.update(tokens + [8, 952]) == 5


def test_rolling_hash_indexed_collisions_survive_eviction(monkeypatch):
    import vllm.v1.core.rolling_hash as rolling_hash

    monkeypatch.setattr(rolling_hash, "_MOD", 1)
    monkeypatch.setattr(rolling_hash.RollingHashDetector, "MAX_CANDIDATES", 9)
    detector = rolling_hash.RollingHashDetector(2, 2, start_index=0)
    tokens = list(range(20))
    assert detector.update(tokens) is None
    assert detector.update(tokens + [99, 18]) is None
    assert detector.update(tokens + [99, 18, 19]) == 5


@pytest.mark.parametrize("capacity,tokens", [(2, [1, 2, 3, 2]), (3, [1, 2, 3, 4, 3])])
def test_rolling_hash_collisions_keep_retained_windows_when_full(
    monkeypatch, capacity, tokens
):
    import vllm.v1.core.rolling_hash as rolling_hash

    monkeypatch.setattr(rolling_hash, "_MOD", 1)
    monkeypatch.setattr(rolling_hash.RollingHashDetector, "MAX_CANDIDATES", capacity)
    detector = rolling_hash.RollingHashDetector(1, 2, start_index=0)
    assert detector.update(tokens[:-1]) is None
    assert detector.update(tokens) == 3


def test_rolling_hash_refreshes_recent_matches(monkeypatch):
    from vllm.v1.core.rolling_hash import RollingHashDetector

    monkeypatch.setattr(RollingHashDetector, "MAX_CANDIDATES", 3)
    detector = RollingHashDetector(1, 3, start_index=0)
    assert detector.update([1, 2, 3, 1, 4]) is None
    assert detector.update([1, 2, 3, 1, 4, 1]) == 6


def test_rolling_hash_eviction_restarts_count_and_span(monkeypatch):
    from vllm.v1.core.rolling_hash import RollingHashDetector

    monkeypatch.setattr(RollingHashDetector, "MAX_CANDIDATES", 3)
    detector = RollingHashDetector(1, 3, start_index=0)
    tokens = [1, 1, 2, 3, 4]
    assert detector.update(tokens) is None
    assert detector.update(tokens + [1, 1]) is None
    assert detector.update(tokens + [1, 1, 1]) == 3


@pytest.mark.parametrize("capacity,period,expected", [(1, 1, 3), (3, 1, 3), (3, 3, 7)])
def test_rolling_hash_full_table_admits_new_loops(
    monkeypatch, capacity, period, expected
):
    from vllm.v1.core.rolling_hash import RollingHashDetector

    monkeypatch.setattr(RollingHashDetector, "MAX_CANDIDATES", capacity)
    detector = RollingHashDetector(1, 3, start_index=0)
    tokens = [token for token in range(10, 10 + capacity) for _ in range(2)]
    loop = list(range(1, period + 1)) * 3
    assert detector.update(tokens + loop[: expected - 1]) is None
    assert detector.update(tokens + loop[:expected]) == expected


def _rolling_request(*, min_tokens=0):
    return Request(
        request_id="rolling",
        prompt_token_ids=[7] * 20,
        pooling_params=None,
        sampling_params=SamplingParams(
            max_tokens=20000,
            min_tokens=min_tokens,
        ),
    )


@pytest.mark.parametrize("period,expected", [(1, 5136), (2, 5145)])
def test_rolling_hash_default_gate_and_trigger_length(period, expected):
    request = _rolling_request()
    for index in range(expected):
        request.append_output_token_ids(10 + index % period)
        assert check_stop(request, 30000, True) == (index + 1 == expected)
        if index + 1 < 5000:
            assert request.repetition_detector is None
    assert request.status == RequestStatus.FINISHED_REPETITION
    assert request.stop_reason == "repetition_detected"
    assert check_rolling_hash_repetition(request) == expected - 4999


@pytest.mark.parametrize("min_tokens,expected", [(5005, 5136), (6000, 6000)])
def test_rolling_hash_fixed_start_respects_min_tokens(
    min_tokens, expected, caplog_vllm
):
    caplog_vllm.set_level("INFO", logger="vllm.v1.core.sched.utils")
    request = _rolling_request(min_tokens=min_tokens)
    for length in range(1, expected + 1):
        request.append_output_token_ids(7)
        assert check_stop(request, 30000, True) == (length == expected)
        if length < min_tokens:
            assert request.repetition_detector is None
    assert check_rolling_hash_repetition(request) == 137
    assert f"output_tokens={expected} repetition_span_tokens=137" in caplog_vllm.text


def test_rolling_hash_shared_params_do_not_share_or_mutate_state():
    first = _rolling_request()
    second = _rolling_request()
    second.sampling_params = first.sampling_params
    first.append_output_token_ids([7] * 5135)
    second.append_output_token_ids([7] * 5135)
    assert not check_stop(first, 30000, True)
    assert not check_stop(second, 30000, True)
    first.append_output_token_ids(7)
    assert check_stop(first, 30000, True)
    assert not check_stop(second, 30000, True)
    assert first.sampling_params.repetition_detection is None


# ============================================================================
# UNIT TESTS - check_sequence_repetition function
# ============================================================================


class TestCheckSequenceRepetition:
    """Unit tests for the check_sequence_repetition function."""

    def test_simple_repetition_detected(self):
        """Test detection of simple repetitive patterns."""
        token_ids = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        params = RepetitionDetectionParams(
            max_pattern_size=3,
            min_pattern_size=2,
            min_count=3,
        )
        assert check_sequence_repetition(token_ids, params)

    def test_repetition_below_min_count(self):
        """Test that pattern below min_count is not detected."""
        token_ids = [1, 2, 3, 1, 2, 3]
        params = RepetitionDetectionParams(
            max_pattern_size=3,
            min_pattern_size=2,
            min_count=3,
        )
        assert not check_sequence_repetition(token_ids, params)

    def test_two_token_pattern(self):
        """Test detection of 2-token patterns."""
        token_ids = [1, 2, 1, 2, 1, 2, 1, 2]
        params = RepetitionDetectionParams(
            max_pattern_size=5,
            min_pattern_size=2,
            min_count=4,
        )
        assert check_sequence_repetition(token_ids, params)

    def test_no_repetition_varied_sequence(self):
        """Test that non-repetitive sequences are not flagged."""
        token_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        params = RepetitionDetectionParams(
            max_pattern_size=5,
            min_pattern_size=2,
            min_count=2,
        )
        assert not check_sequence_repetition(token_ids, params)

    def test_partial_repetition_not_detected(self):
        """Test that incomplete repetitions are not detected."""
        token_ids = [1, 2, 3, 1, 2, 3, 1, 2, 4]
        params = RepetitionDetectionParams(
            max_pattern_size=3,
            min_pattern_size=2,
            min_count=3,
        )
        assert not check_sequence_repetition(token_ids, params)

    def test_empty_token_list(self):
        """Test with empty token list."""
        params = RepetitionDetectionParams(
            max_pattern_size=3,
            min_pattern_size=2,
            min_count=2,
        )
        assert not check_sequence_repetition([], params)

    def test_detection_disabled_max_size_zero(self):
        """Test that zero max_pattern_size disables detection."""
        token_ids = [1, 2, 1, 2, 1, 2]
        params = RepetitionDetectionParams()
        assert not check_sequence_repetition(token_ids, params)

    def test_invalid_min_count(self):
        """Test that min_count < 2 returns False."""
        token_ids = [1, 2, 1, 2]
        params = RepetitionDetectionParams()
        assert not check_sequence_repetition(token_ids, params)

    def test_repetition_at_end_of_sequence(self):
        """Test detection when repetition occurs at the end."""
        token_ids = [1, 2, 3, 4, 5, 6, 5, 6, 5, 6]
        params = RepetitionDetectionParams(
            max_pattern_size=3,
            min_pattern_size=2,
            min_count=3,
        )
        assert check_sequence_repetition(token_ids, params)

    def test_large_pattern_many_repetitions(self):
        """Test large pattern repeated many times."""
        token_ids = [1, 2, 3, 4, 5, 6, 7, 8] * 5
        params = RepetitionDetectionParams(
            max_pattern_size=10,
            min_pattern_size=2,
            min_count=3,
        )
        assert check_sequence_repetition(token_ids, params)


# ============================================================================
# INTEGRATION TESTS - check_stop with repetition detection
# ============================================================================


class TestRepetitionDetectionIntegration:
    """Integration tests for repetition detection in check_stop."""

    def test_basic_repetition_stops_generation(self):
        """Test that repetition is detected and stops generation."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 10, 20])
        assert check_stop(request, max_model_len=1024)
        assert request.status == RequestStatus.FINISHED_REPETITION
        assert request.stop_reason == "repetition_detected"

    def test_detection_disabled_no_stop(self):
        """Test that disabled detection doesn't stop generation."""
        params = SamplingParams(
            max_tokens=100,
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 10, 20])
        assert not check_stop(request, max_model_len=1024)

    def test_repetition_respects_min_tokens(self):
        """Test that repetition detection respects min_tokens."""
        params = SamplingParams(
            min_tokens=10,
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 10, 20])
        assert not check_stop(request, max_model_len=1024)

    def test_no_repetition_continues_generation(self):
        """Test that non-repetitive tokens don't stop generation."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 30, 40, 50, 60])
        assert not check_stop(request, max_model_len=1024)

    def test_pattern_at_size_boundary(self):
        """Test detection at exact pattern size boundary."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=3,
                min_pattern_size=3,
                min_count=2,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 30, 10, 20, 30])
        assert check_stop(request, max_model_len=1024)
        assert request.status == RequestStatus.FINISHED_REPETITION

    def test_multiple_pattern_sizes_checked(self):
        """Test that function checks pattern sizes in range."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10])
        assert check_stop(request, max_model_len=1024)
        assert request.status == RequestStatus.FINISHED_REPETITION

    def test_eos_takes_precedence_over_repetition(self):
        """Test that EOS token stops before repetition check."""
        params = SamplingParams(
            max_tokens=100,
            stop_token_ids=[999],
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 999])
        assert check_stop(request, max_model_len=1024)
        assert request.status == RequestStatus.FINISHED_STOPPED

    def test_min_pattern_size_filters_small_patterns(self):
        """Test that min_pattern_size filters out smaller patterns."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=3,
                min_count=3,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 10, 20])
        assert not check_stop(request, max_model_len=1024)

    def test_high_repetition_threshold(self):
        """Test that high min_count requires many repetitions."""
        params = SamplingParams(
            max_tokens=100,
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=5,
                min_pattern_size=2,
                min_count=5,
            ),
        )
        request = Request(
            request_id="test",
            prompt_token_ids=[1],
            sampling_params=params,
            pooling_params=None,
        )
        request.append_output_token_ids([10, 20, 10, 20, 10, 20])
        assert not check_stop(request, max_model_len=1024)
