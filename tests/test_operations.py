"""What a platform needs from the app: health, readiness, metrics, and staying responsive."""

import asyncio
import os
import sys
import threading
from pathlib import Path

os.environ["RAG_TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pytest

import main as app_module


@pytest.fixture
def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://test")


@pytest.mark.asyncio
async def test_health_answers_while_a_question_is_being_answered(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_answer(*_args, **_kwargs):
        started.set()
        release.wait(5)
        return "done", ""

    monkeypatch.setattr(app_module.rag_engine, "retrieve", lambda *a, **k: (["text"], [{"source": "a.txt"}]))
    monkeypatch.setattr(app_module.llm_client, "generate_answer", slow_answer)
    async with client:
        question = asyncio.create_task(client.post("/api/chat", json={"question": "hello"}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            health = await client.get("/api/health")
            still_answering = not question.done()
        finally:
            release.set()
        assert health.status_code == 200
        assert still_answering, "the server was blocked until the answer was finished"
        assert (await question).json()["answer"] == "done"


@pytest.mark.asyncio
async def test_not_ready_without_the_language_model(client, monkeypatch):
    async with client:
        assert (await client.get("/api/ready")).status_code == 200
        monkeypatch.setattr(app_module.llm_client, "is_ready", lambda: False)
        assert (await client.get("/api/ready")).status_code == 503
        assert (await client.get("/api/health")).status_code == 200


@pytest.mark.asyncio
async def test_metrics_use_route_patterns_not_file_names(client):
    async with client:
        await client.get("/api/documents/private-name.txt")
        body = (await client.get("/metrics")).text
    assert 'route="/api/documents/{filename}"' in body
    assert "private-name" not in body
    assert "rag_retrieval_seconds_bucket" in body
