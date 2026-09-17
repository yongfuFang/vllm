# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for VLLMUnprocessableEntityError and media fetch error handling.

Verifies that media download failures return appropriate 4xx responses.
"""

import socket
import ssl
from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import requests

from vllm.connections import HTTPConnection, MediaDownloadSizeExceededError
from vllm.entrypoints.serve import create_error_response
from vllm.exceptions import VLLMClientError, VLLMUnprocessableEntityError
from vllm.multimodal.media import MediaConnector


class TestVLLMUnprocessableEntityError:
    """Tests for VLLMUnprocessableEntityError exception."""

    def test_creation(self):
        exc = VLLMUnprocessableEntityError("Test error")
        assert str(exc) == "Test error"
        assert exc.parameter is None

    def test_creation_with_parameter_and_value(self):
        exc = VLLMUnprocessableEntityError(
            "Test error",
            parameter="image_url",
            value="https://example.com/image.jpg",
        )
        assert "parameter=image_url" in str(exc)
        assert "value=https://example.com/image.jpg" in str(exc)

    def test_is_client_error_subclass(self):
        exc = VLLMUnprocessableEntityError("Test")
        assert isinstance(exc, VLLMClientError)


class TestMediaConnectorErrorHandling:
    """Tests for MediaConnector error handling."""

    @pytest.mark.asyncio
    async def test_fetch_image_async_404(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=404,
                message="Not Found",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async("https://example.com/missing.jpg")

            assert create_error_response(exc_info.value).error.code == 422

    @pytest.mark.asyncio
    async def test_fetch_image_async_dns_error(self):
        """A failed media DNS lookup is reported as an unprocessable input."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientConnectorDNSError(
                connection_key=MagicMock(),
                os_error=MagicMock(),
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async(
                    "https://nonexistent.example/image.jpg"
                )

            assert create_error_response(exc_info.value).error.code == 422

    @pytest.mark.asyncio
    async def test_fetch_image_async_500_returns_422(self):
        """An upstream failure must not become a vLLM server error."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=500,
                message="Internal Server Error",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async("https://example.com/image.jpg")

            assert create_error_response(exc_info.value).error.code == 422
            assert "HTTP 500" in str(exc_info.value)

    def test_fetch_image_404(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=404,
                message="Not Found",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/missing.jpg")

            assert create_error_response(exc_info.value).error.code == 422

    def test_fetch_image_connection_error(self):
        """Connection failures are reported as unprocessable media inputs."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientConnectionError("Connection refused")

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/image.jpg")

            assert create_error_response(exc_info.value).error.code == 422

    def test_fetch_image_download_size_limit_error(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = MediaDownloadSizeExceededError(256 * 1024 * 1024)

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/image.jpg")

            assert "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=256" in str(exc_info.value)


class TestErrorResponse:
    """Tests for error response creation."""

    def test_unprocessable_entity_returns_422(self):
        exc = VLLMUnprocessableEntityError(
            "Failed to fetch media from URL: Cannot connect",
            parameter="image_url",
            value="https://example.com/image.jpg",
        )

        response = create_error_response(exc)

        assert response.error.code == HTTPStatus.UNPROCESSABLE_ENTITY.value
        assert response.error.type == "UnprocessableEntityError"
        assert response.error.param == "image_url"

    def test_unprocessable_entity_message(self):
        exc = VLLMUnprocessableEntityError("Test error message")
        response = create_error_response(exc)

        assert response.error.message == "Test error message"
        assert response.error.code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "exc, error_label",
    [
        (aiohttp.InvalidURL("Invalid redirect URL"), "Invalid URL format"),
        (requests.exceptions.InvalidURL("Invalid redirect URL"), "Invalid URL format"),
        (
            aiohttp.ClientSSLError(MagicMock(), OSError("Invalid certificate")),
            "ClientSSLError",
        ),
        (aiohttp.ClientPayloadError("Incomplete response"), "ClientPayloadError"),
        (aiohttp.TooManyRedirects(MagicMock(), ()), "TooManyRedirects"),
        (requests.exceptions.SSLError("Invalid certificate"), "SSLError"),
        (requests.exceptions.ConnectionError("Connection refused"), "ConnectionError"),
        (requests.exceptions.TooManyRedirects(), "TooManyRedirects"),
        (requests.exceptions.ChunkedEncodingError(), "ChunkedEncodingError"),
    ],
)
async def test_media_download_failures_return_422(use_async, exc, error_label):
    """Both download paths classify transport failures as media input errors."""
    connector = MediaConnector()
    method = "async_get_bytes" if use_async else "get_bytes"
    with (
        patch.object(connector.connection, method, side_effect=exc),
        pytest.raises(VLLMUnprocessableEntityError) as caught,
    ):
        if use_async:
            await connector.fetch_image_async("https://example.com/image.jpg")
        else:
            connector.fetch_image("https://example.com/image.jpg")
    response = create_error_response(caught.value)
    assert response.error.code == 422
    assert response.error.param is None
    assert f"{error_label}: {exc}" in response.error.message
    assert caught.value.__cause__ is exc


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 410, 429, 500, 503])
async def test_upstream_http_errors_return_422(use_async, status):
    """Upstream status is diagnostic information, not the vLLM HTTP status."""
    connector = MediaConnector()
    if use_async:
        exc = aiohttp.ClientResponseError(MagicMock(), (), status=status)
        method = "async_get_bytes"
    else:
        upstream = requests.Response()
        upstream.status_code = status
        exc = requests.exceptions.HTTPError(response=upstream)
        method = "get_bytes"
    with (
        patch.object(connector.connection, method, side_effect=exc),
        pytest.raises(VLLMUnprocessableEntityError) as caught,
    ):
        if use_async:
            await connector.fetch_image_async("https://example.com/image.jpg")
        else:
            connector.fetch_image("https://example.com/image.jpg")
    response = create_error_response(caught.value)
    assert response.error.code == 422
    assert f"HTTP {status}" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError(),
        aiohttp.ServerTimeoutError(),
        requests.exceptions.Timeout(),
    ],
)
async def test_media_timeout_has_resource_message(use_async, exc):
    connector = MediaConnector()
    url = "https://example.com/video.mp4"
    method = "async_get_bytes" if use_async else "get_bytes"
    with (
        patch.object(connector.connection, method, side_effect=exc),
        pytest.raises(VLLMUnprocessableEntityError) as caught,
    ):
        if use_async:
            await connector.fetch_image_async(url)
        else:
            connector.fetch_image(url)
    message = f"Failed to fetch media from URL: Timeout error (value={url})"
    assert caught.value.value == url
    assert str(caught.value) == message
    response = create_error_response(caught.value)
    assert response.error.code == 422
    assert response.error.message == message
    assert caught.value.__cause__ is exc


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "location", ["ftp://127.0.0.1/image.jpg", "http://[invalid/image.jpg"]
)
async def test_invalid_redirect_target_returns_422(
    use_async, location, local_asset_server, monkeypatch
):
    """An invalid redirect target must not be classified as invalid user input."""

    def redirect(handler):
        handler.send_response(302)
        handler.send_header("Location", location)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    monkeypatch.setenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1")
    monkeypatch.setattr(
        local_asset_server.server.RequestHandlerClass, "do_GET", redirect
    )
    connection = HTTPConnection()
    connector = MediaConnector(connection=connection)
    url = local_asset_server.url_for("redirect")
    try:
        with pytest.raises(VLLMUnprocessableEntityError) as caught:
            if use_async:
                await connector.fetch_image_async(url)
            else:
                connector.fetch_image(url)
        assert create_error_response(caught.value).error.code == 422
        assert caught.value.__cause__ is not None
    finally:
        if use_async:
            await (await connection.get_async_client()).close()
        else:
            connection.get_sync_client().close()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "exc",
    [
        ConnectionError("Connection reset"),
        socket.gaierror("Name resolution failed"),
        ssl.SSLError("Invalid certificate"),
        ValueError("Invalid redirect target"),
    ],
)
async def test_low_level_download_failures_return_422(use_async, exc):
    """Network failures and ValueError still reject the supplied resource."""
    connector = MediaConnector()
    method = "async_get_bytes" if use_async else "get_bytes"
    with (
        patch.object(connector.connection, method, side_effect=exc),
        pytest.raises(VLLMUnprocessableEntityError) as caught,
    ):
        if use_async:
            await connector.fetch_image_async("https://example.com/image.jpg")
        else:
            connector.fetch_image("https://example.com/image.jpg")
    assert caught.value.__cause__ is exc
    assert f"{type(exc).__name__}: {exc}" in str(caught.value)
    response = create_error_response(caught.value)
    assert response.error.code == 422
    assert f"{type(exc).__name__}: {exc}" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "exc",
    [
        AttributeError("Missing client attribute"),
        KeyError("missing_key"),
        IndexError("Invalid internal index"),
        RuntimeError("Session is closed"),
        AssertionError("Invalid internal state"),
        OSError("Unknown I/O failure"),
    ],
)
async def test_internal_download_errors_remain_500(use_async, exc):
    """Internal failures must not be presented as invalid media inputs."""
    connector = MediaConnector()
    method = "async_get_bytes" if use_async else "get_bytes"
    with (
        patch.object(connector.connection, method, side_effect=exc),
        pytest.raises(type(exc)) as caught,
    ):
        if use_async:
            await connector.fetch_image_async("https://example.com/image.jpg")
        else:
            connector.fetch_image("https://example.com/image.jpg")
    assert caught.value is exc
    response = create_error_response(caught.value)
    assert response.error.code == 500
    assert response.error.type == "InternalServerError"
