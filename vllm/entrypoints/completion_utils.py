# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.config import ModelConfig
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.inputs.llm import MultiModalDataDict, MultiModalUUIDDict
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    _parse_chat_message_content_part,
)


async def parse_completion_multimodal_data(
    request: CompletionRequest,
    model_config: ModelConfig,
) -> tuple[
    MultiModalDataDict | None,
    MultiModalUUIDDict | None,
]:
    multi_modal_data = request.multi_modal_data
    if not multi_modal_data:
        return None, None
    mm_tracker = AsyncMultiModalItemTracker(model_config)

    mm_parser = mm_tracker.create_parser()
    for part in multi_modal_data:
        _parse_chat_message_content_part(
            part,
            mm_parser,
            wrap_dicts=True,
            interleave_strings=False,
        )
    mm_data, mm_uuids = await mm_tracker.resolve_items()
    return mm_data, mm_uuids
