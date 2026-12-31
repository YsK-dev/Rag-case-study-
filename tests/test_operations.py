"""What a platform needs from the app: health, readiness, metrics, and staying responsive."""

import asyncio
import os
import socket
import sys
import threading
from pathlib import Path

os.environ["RAG_TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pytest

import main as app_module
import llm_client  # main puts src/ on the path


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


@pytest.mark.asyncio
async def test_simultaneous_questions_in_one_conversation_keep_every_message(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "CHAT_HISTORY_DIR", tmp_path)
    async with client:
        for _ in range(10):
            replies = await asyncio.gather(*(client.post(
                "/api/chat", json={"question": f"question {i}", "conversation_id": "shared"}) for i in range(5)))
            assert all(r.status_code == 200 for r in replies)
        messages = (await client.get("/api/chat/history/shared")).json()["messages"]
    assert len(messages) == 10 * 5 * 2


def test_damaged_history_file_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "CHAT_HISTORY_DIR", tmp_path)
    (tmp_path / "c1.json").write_text('[{"role": "user", "content": "half a fi')
    app_module._save_chat_message("c1", {"role": "user", "content": "new"})
    assert [m["content"] for m in app_module._load_chat_history("c1")] == ["new"]
    assert "half a fi" in next(tmp_path.glob("c1.damaged-*")).read_text()


@pytest.fixture
def real_llm_client(monkeypatch):
    """The real Ollama client, pointed at a server that accepts connections and never answers."""
    server = socket.create_server(("127.0.0.1", 0))
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.getsockname()[1]}")
    monkeypatch.setenv("RAG_LLM_TIMEOUT", "0.5")
    monkeypatch.setattr(app_module, "llm_client", llm_client.OllamaClient())
    monkeypatch.setattr(app_module.rag_engine, "retrieve", lambda *a, **k: (["text"], [{"source": "a.txt"}]))
    yield
    server.close()


@pytest.mark.asyncio
async def test_hanging_language_model_gives_an_error_not_an_answer(client, real_llm_client):
    def errors():
        return app_module.LLM_ERRORS.labels("qwen3:1.7b")._value.get()

    before = errors()
    async with client:
        reply = await client.post("/api/chat", json={"question": "hello"})
        assert reply.status_code == 503 and "answer" not in reply.json()
        streamed = await client.post("/api/chat", json={"question": "hello", "stream": True})
        assert 'data: {"error"' in streamed.text and '"token"' not in streamed.text
        assert (await client.get("/api/ready")).status_code == 503
    assert errors() == before + 2


def test_a_missing_server_is_noticed_quickly_while_answers_may_be_slow(monkeypatch):
    monkeypatch.setenv("RAG_LLM_TIMEOUT", "300")
    timeout = llm_client.OllamaClient()._client._client.timeout
    assert (timeout.connect, timeout.read) == (5, 300)


@pytest.mark.asyncio
async def test_too_many_questions_are_refused_and_slots_come_back(client, monkeypatch):
    monkeypatch.setattr(app_module, "_answer_slots", threading.BoundedSemaphore(1))
    async with client:
        for stream in (False, True, False):
            assert (await client.post("/api/chat", json={"question": "hi", "stream": stream})).status_code == 200
        app_module._answer_slots.acquire()
        reply = await client.post("/api/chat", json={"question": "hi"})
        assert reply.status_code == 503 and reply.headers["retry-after"]
        assert app_module.BUSY_MSG in (await client.post("/api/chat", json={"question": "hi", "stream": True})).text


@pytest.mark.asyncio
async def test_upload_size_limit(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(app_module, "MAX_UPLOAD_MB", 0)
    async with client:
        assert (await client.post("/api/upload", files={"file": ("a.txt", b"some text")})).status_code == 413
    assert not list(tmp_path.iterdir())
