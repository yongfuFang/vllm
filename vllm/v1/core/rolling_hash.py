# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from vllm.v1.request import Request

ROLLING_HASH_WINDOW = 128
ROLLING_HASH_THRESHOLD = 10
ROLLING_HASH_MIN_OUTPUT_TOKENS = 5000

_BASE = 131
_MOD = (1 << 61) - 1


@dataclass(slots=True)
class _Candidate:
    start: int
    hash_value: int
    count: int = 1
    window: tuple[int, ...] | None = None


class RollingHashDetector:
    """Count exact output windows incrementally, using hashes as a prefilter.

    The caller owns the append-only token history. Small collision buckets
    reference it by offset; large buckets index copies of exact windows.
    LRU eviction bounds storage at the cost of forgetting inactive windows.
    """

    MAX_CANDIDATES = 10000
    COLLISION_INDEX_THRESHOLD = 8

    def __init__(self, window: int, threshold: int, start_index: int) -> None:
        if window < 1 or threshold < 2 or start_index < 0:
            raise ValueError(
                "window >= 1, threshold >= 2 and start_index >= 0 required"
            )
        self.window = window
        self.threshold = threshold
        self._start_index = start_index
        self._cursor = start_index
        self._hash = 0
        self._power = pow(_BASE, window - 1, _MOD)
        self._buckets: dict[
            int, _Candidate | list[_Candidate] | dict[tuple[int, ...], _Candidate]
        ] = {}
        self._candidates: OrderedDict[int, _Candidate] = OrderedDict()
        self._repetition_span_tokens: int | None = None

    def update(self, token_ids: Sequence[int]) -> int | None:
        """Consume new tokens and return the first detected repetition span, if any."""
        if self._repetition_span_tokens is not None:
            return self._repetition_span_tokens
        while self._cursor < len(token_ids):
            index = self._cursor
            if index - self._start_index >= self.window:
                self._hash -= token_ids[index - self.window] * self._power
            self._hash = (self._hash * _BASE + token_ids[index]) % _MOD
            self._cursor += 1
            if self._cursor - self._start_index < self.window:
                continue

            start = self._cursor - self.window
            bucket = self._buckets.get(self._hash)
            candidate = None
            if isinstance(bucket, dict):
                candidate = bucket.get(tuple(token_ids[start : self._cursor]))
            elif bucket is not None:
                for entry in (bucket,) if isinstance(bucket, _Candidate) else bucket:
                    if (
                        token_ids[entry.start : entry.start + self.window]
                        == token_ids[start : self._cursor]
                    ):
                        candidate = entry
                        break
            if candidate is None:
                self._add_candidate(start, token_ids)
            else:
                candidate.count += 1
                self._candidates.move_to_end(candidate.start)
                if candidate.count >= self.threshold:
                    self._repetition_span_tokens = self._cursor - candidate.start
                    return self._repetition_span_tokens
        return None

    def _add_candidate(self, start: int, token_ids: Sequence[int]) -> None:
        if len(self._candidates) >= self.MAX_CANDIDATES:
            self._evict_candidate()
        candidate = _Candidate(start, self._hash)
        self._candidates[start] = candidate
        bucket = self._buckets.get(self._hash)
        if bucket is None:
            self._buckets[self._hash] = candidate
            return
        if isinstance(bucket, _Candidate):
            self._buckets[self._hash] = [bucket, candidate]
            return
        if isinstance(bucket, list):
            if len(bucket) < self.COLLISION_INDEX_THRESHOLD:
                bucket.append(candidate)
                return
            indexed = {}
            for entry in bucket:
                entry.window = tuple(token_ids[entry.start : entry.start + self.window])
                indexed[entry.window] = entry
            bucket = self._buckets[self._hash] = indexed
        candidate.window = tuple(token_ids[start : self._cursor])
        bucket[candidate.window] = candidate

    def _evict_candidate(self) -> None:
        _, candidate = self._candidates.popitem(last=False)
        bucket = self._buckets[candidate.hash_value]
        if isinstance(bucket, _Candidate):
            del self._buckets[candidate.hash_value]
            return
        if isinstance(bucket, dict):
            assert candidate.window is not None
            del bucket[candidate.window]
        else:
            bucket.remove(candidate)
            if len(bucket) == 1:
                self._buckets[candidate.hash_value] = bucket[0]
        if not bucket:
            del self._buckets[candidate.hash_value]


def check_rolling_hash_repetition(request: Request) -> int | None:
    """Return the token span covering the first and triggering matching windows."""
    if request.repetition_detector is None:
        if request.num_output_tokens < ROLLING_HASH_MIN_OUTPUT_TOKENS:
            return None
        request.repetition_detector = RollingHashDetector(
            window=ROLLING_HASH_WINDOW,
            threshold=ROLLING_HASH_THRESHOLD,
            start_index=ROLLING_HASH_MIN_OUTPUT_TOKENS - 1,
        )
    return request.repetition_detector.update(request.output_token_ids)
