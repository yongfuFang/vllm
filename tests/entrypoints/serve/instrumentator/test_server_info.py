# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.instrumentator import (
    register_instrumentator_api_routers,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_aigw_server_info_contract_is_registered_in_production():
    app = FastAPI()
    register_instrumentator_api_routers(app)
    app.state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=4),
        scheduler_config=SimpleNamespace(
            max_num_seqs=256,
            max_num_batched_tokens=8192,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            kv_cache_size_tokens=131072,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
        ),
        model_config=SimpleNamespace(enforce_eager=False),
    )

    paths = {getattr(route, "path", None) for route in app.routes}
    assert "/server_info" in paths
    assert "/simple_server_info" in paths

    response = TestClient(app).get("/simple_server_info")
    response.raise_for_status()
    assert response.json() == {
        "dp_size": 4,
        "max_running_requests": 256,
        "page_size": 128,
        "max_total_tokens": 131072,
        "graph_batch_sizes": [1, 2, 4, 8, 16],
        "chunked_prefill_size": 8192,
    }


def test_aigw_server_info_reports_no_graph_batches_in_eager_mode():
    app = FastAPI()
    register_instrumentator_api_routers(app)
    app.state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(
            max_num_seqs=1,
            max_num_batched_tokens=1024,
        ),
        cache_config=SimpleNamespace(
            block_size=64,
            kv_cache_size_tokens=4096,
        ),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4]),
        model_config=SimpleNamespace(enforce_eager=True),
    )

    response = TestClient(app).get("/simple_server_info")
    response.raise_for_status()
    assert response.json()["graph_batch_sizes"] == []
