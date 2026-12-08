import os
import sys
import time
from pathlib import Path

os.environ.pop("XRAY_STUB", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

LATENCY: dict[str, float] = {}


@pytest.fixture(scope="session")
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def timed(client):
    def call(name, method, url, **kw):
        t = time.perf_counter()
        r = getattr(client, method)(url, **kw)
        LATENCY[name] = round(time.perf_counter() - t, 3)
        return r
    return call


def pytest_sessionfinish(session, exitstatus):
    if LATENCY:
        print("\nLATENCY (s):", LATENCY)
