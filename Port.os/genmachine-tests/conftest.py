"""Shared fixtures and options for the GenMachine Ren 13-i4 test framework."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from genmachine import adapters
from genmachine.cases import seed_of

ROOT = Path(__file__).resolve().parent


def pytest_addoption(parser):
    g = parser.getgroup("genmachine")
    g.addoption("--backend", choices=("mock", "device"), default=os.environ.get("GENM_BACKEND", "mock"),
                help="mock: run in-process; device: run against the GenMachine")
    g.addoption("--device-url", default=os.environ.get("GENM_DEVICE_URL", "http://127.0.0.1:8700"),
                help="GenMachine agent base URL (device backend)")
    g.addoption("--ollama-url", default=os.environ.get("GENM_OLLAMA_URL", "http://127.0.0.1:11434"))
    g.addoption("--llm-model", default=os.environ.get("GENM_LLM_MODEL", "qwen2.5:1.5b"))
    g.addoption("--corpus", default=os.environ.get("GENM_CORPUS", str(ROOT / "data")),
                help="folder with voice/*.wav and vision/*.png|json for the device backend")
    g.addoption("--sample-pct", type=float, default=100.0,
                help="run a deterministic N%% subset of cases (same subset every run)")


def pytest_collection_modifyitems(config, items):
    pct = config.getoption("--sample-pct")
    if pct < 100:
        keep, drop = [], []
        for item in items:
            (keep if seed_of(item.nodeid) % 10_000 < pct * 100 else drop).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep
    if config.getoption("--backend") == "mock":
        skip = pytest.mark.skip(reason="timing budget: only meaningful on the device (--backend device)")
        for item in items:
            if item.get_closest_marker("device_timing"):
                item.add_marker(skip)


def pytest_report_header(config):
    return f"genmachine backend: {config.getoption('--backend')}"


@pytest.fixture(scope="session")
def backend(request) -> str:
    return request.config.getoption("--backend")


@pytest.fixture(scope="session")
def voice(request, backend):
    if backend == "mock":
        return adapters.MockVoice()
    return adapters.DeviceVoice(Path(request.config.getoption("--corpus")))


@pytest.fixture(scope="session")
def vision(request, backend):
    if backend == "mock":
        return adapters.MockVision()
    return adapters.DeviceVision(Path(request.config.getoption("--corpus")))


@pytest.fixture(scope="session")
def llm(request, backend):
    if backend == "mock":
        return adapters.MockLLM()
    client = adapters.OllamaLLM(request.config.getoption("--ollama-url"), request.config.getoption("--llm-model"))
    client.check()
    return client


@pytest.fixture(scope="session")
def logic(request, backend):
    if backend == "mock":
        return adapters.MockLogic()
    agent = adapters.DeviceLogic(request.config.getoption("--device-url"))
    agent.check()
    return agent


@pytest.fixture(scope="session")
def http(request, backend, logic):
    if backend == "mock":
        return adapters.MockHttp()
    return adapters.DeviceHttp(request.config.getoption("--device-url"))
