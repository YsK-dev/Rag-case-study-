"""Questions while documents change. Real ChromaDB and FAISS, fake model, nothing is downloaded."""

import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("sentence_transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rag_engine  # noqa: E402
from test_embedders import engine  # noqa: E402


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text + " This filler sentence makes the text long enough to be stored as a passage.")
    return str(path)


def add(e, path):
    assert e.ingest_file(path).startswith("Successfully processed")


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_replaced_document_is_not_served_from_an_old_keyword_index(tmp_path, monkeypatch, backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    e = engine(tmp_path / "db", backend=backend)
    add(e, write(tmp_path, "office.txt", "The office password is oldpass today."))
    add(e, write(tmp_path, "food.txt", "Lunch is soup with bread and salad."))
    add(e, write(tmp_path, "cars.txt", "The garage opens at nine for visitors."))

    building, replaced = threading.Event(), threading.Event()
    real = rag_engine.BM25Okapi

    def slow_index(corpus):
        if not replaced.is_set():
            building.set()
            assert replaced.wait(10)
        return real(corpus)

    monkeypatch.setattr(rag_engine, "BM25Okapi", slow_index)
    question = threading.Thread(target=e._bm25_search, args=("password",))
    question.start()
    assert building.wait(10)
    e.delete_document("office.txt")
    add(e, write(tmp_path, "office.txt", "The office password is newpass today."))
    replaced.set()
    question.join(10)

    docs, _ = e._bm25_search("password")
    assert len(docs) == 1 and "newpass" in docs[0]


def test_faiss_search_during_a_delete_still_finds_the_other_documents(tmp_path, monkeypatch):
    faiss = pytest.importorskip("faiss")
    e = engine(tmp_path / "db", backend="faiss")
    add(e, write(tmp_path, "keep.txt", "The garage opens at nine for visitors."))
    add(e, write(tmp_path, "gone.txt", "Lunch is soup with bread and salad."))
    seen = []
    real = faiss.IndexFlatL2

    def search_while_rebuilding(dim):
        found = e._faiss_query(e.embed_query("garage")[0].tolist(), 5)
        seen.append({m["source"] for m in found["metadatas"][0]})
        return real(dim)

    embedded = len(e.embedding_model.seen)
    monkeypatch.setattr(rag_engine.faiss, "IndexFlatL2", search_while_rebuilding)
    e.delete_document("gone.txt")
    assert seen == [{"keep.txt", "gone.txt"}]
    assert len(e.embedding_model.seen) == embedded + 1, "only the question is embedded, not the documents again"
    found = e._faiss_query(e.embed_query("garage")[0].tolist(), 5)
    assert [m["source"] for m in found["metadatas"][0]] == ["keep.txt"]


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_questions_during_repeated_uploads(tmp_path, backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    e = engine(tmp_path / "db", backend=backend)
    add(e, write(tmp_path, "keep.txt", "The garage opens at nine for visitors."))
    path = write(tmp_path, "other.txt", "\n\n".join(f"Paragraph {i} about lunch. " * 20 for i in range(40)))
    add(e, path)
    problems, counts, stop = [], [0] * 4, threading.Event()

    def ask(n):
        while not stop.is_set():
            try:
                docs, metas = e.retrieve("garage visitors", top_k=3)
                if not any(m["source"] == "keep.txt" for m in metas):
                    problems.append("the stored document was not found")
            except Exception as error:  # noqa: BLE001
                problems.append(repr(error))
            counts[n] += 1

    threads = [threading.Thread(target=ask, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for _ in range(25):
        e.delete_document("other.txt")
        add(e, path)
    stop.set()
    for t in threads:
        t.join(20)
    assert not problems, (len(problems), problems[:3])
    assert all(counts)
