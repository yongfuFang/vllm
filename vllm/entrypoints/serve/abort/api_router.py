# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal abort endpoint.

Exposes only ``/abort_requests`` — none of the other scale-out surface
(``/render``, ``/derender``, ``/inference/v1/generate``). Intended for
operators of PD-disaggregated deployments who need to release KV blocks that
a prefill (kv_producer) node is holding while waiting for the decode node to
confirm the transfer.

Registered for generation servers. If a dev or tokens-only route has already
registered ``/abort_requests``, this router is skipped. Both paths are covered
by API key authentication when configured.
"""

import json
from http import HTTPStatus

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.post("/abort_requests")
async def abort_requests(raw_request: Request) -> JSONResponse:
    """Abort in-flight or finished-but-not-yet-freed requests.

    Args:
        raw_request: HTTP request carrying a list of engine request IDs.

    Returns:
        200: the engine accepted the abort.
        400: malformed JSON or invalid ``request_ids``.
        500: the engine raised while accepting the abort.
        503: the engine is dead, so nothing was aborted.

    Note:
        Pass the id the engine tracks internally. When the frontend adds a
        random suffix to user-provided ids, the suffixed id is the one the
        scheduler knows about.

        An id the scheduler does not recognize still yields 200: the abort is
        delivered over a one-way engine channel, so this layer cannot observe
        which ids matched. Callers that need certainty should confirm the
        effect out of band (e.g. ``vllm:kv_cache_usage_perc`` dropping for a
        kv_producer node, or ``vllm:num_requests_running`` for an active one).

    """
    try:
        body = await raw_request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"JSON decode error: {e}",
        ) from e

    request_ids = body.get("request_ids") if isinstance(body, dict) else None
    if not isinstance(request_ids, list) or not all(
        isinstance(request_id, str) and request_id for request_id in request_ids
    ):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="'request_ids' must be a list of non-empty strings",
        )

    engine = raw_request.app.state.engine_client

    # Fail loudly when the engine cannot accept the abort at all, rather than
    # queueing it into a dead engine and still answering 200.
    if getattr(engine, "errored", False):
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="Engine is not running; no request was aborted",
        )

    try:
        # Await so that a failure surfaces here instead of being swallowed by a
        # background task. `abort` only enqueues the message, so this does not
        # block on the scheduler actually finishing the request.
        await engine.abort(request_ids)
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail=f"Failed to abort requests: {e}",
        ) from e

    return JSONResponse(
        status_code=HTTPStatus.OK.value,
        content={
            "status": "aborted",
            "request_ids": list(request_ids),
            "count": len(request_ids),
        },
    )


def attach_router(app: FastAPI):
    # Dev mode and `--enable-scale-out` already register their own
    # `/abort_requests`. Keep whichever was registered first and skip the
    # duplicate so FastAPI does not end up with two identical paths.
    for route in app.routes:
        if getattr(route, "path", None) == "/abort_requests":
            return
    app.include_router(router)
