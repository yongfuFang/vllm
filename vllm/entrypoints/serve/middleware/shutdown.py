# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Awaitable
from http import HTTPStatus

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class ShutdownMiddleware:
    """Reject new HTTP requests while the server is shutting down."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if scope["type"] == "http" and getattr(
            scope["app"].state, "is_shutting_down", False
        ):
            response = JSONResponse(
                content={"error": "The server is shutting down."},
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return response(scope, receive, send)
        return self.app(scope, receive, send)
