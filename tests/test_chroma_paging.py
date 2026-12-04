"""Reading a large ChromaDB collection in pages. Nothing is downloaded (fake model, tiny vectors).

ChromaDB refuses to return more than about 32,000 chunks in one request ("too many SQL
variables"), which used to break keyword search, the document list and deleting a document.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("sentence_transformers")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rag_engine  # noqa: E402
from test_embedders import engine  # noqa: E402


def fill(e, n: int, sources: int = 7) -> None:
    """n chunks; chunk i comes from source s{i % sources}, and only the last one has the word 'zebra'."""
    for start in range(0, n, 5000):
        k = range(start, min(n, start + 5000))
        e.collection.add(ids=[f"c{i}" for i in k],
                         documents=[f"chunk {i}" + (" zebra" if i == n - 1 else "") for i in k],
                         embeddings=np.ones((len(k), 4)).tolist(),
                         metadatas=[{"source": f"s{i % sources}"} for i in k])


def test_pages_return_every_chunk_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_engine, "CHROMA_PAGE", 3)
    e = engine(tmp_path)
    fill(e, 10)
    calls = []
    get = e.collection.get

    def spy(**kw):
        calls.append(kw)
        return get(**kw)

    monkeypatch.setattr(e.collection, "get", spy)
    data = e._chroma_all(["documents", "metadatas"])
    assert len(calls) == 4 and all(c["limit"] == 3 for c in calls)
    assert data["ids"] == get(include=[], limit=10)["ids"]
    assert all(d.split()[1] == i[1:] for d, i in zip(data["documents"], data["ids"]))
    assert all(m["source"] == f"s{int(i[1:]) % 7}" for m, i in zip(data["metadatas"], data["ids"]))


def test_chunk_without_metadata_gets_an_empty_dict(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_engine, "CHROMA_PAGE", 2)
    e = engine(tmp_path)
    e.collection.add(ids=["a", "b", "c"], documents=["x", "y", "z"], embeddings=np.ones((3, 4)).tolist(),
                     metadatas=[{"source": "s"}, None, {"source": "s"}])
    data = e._chroma_all(["documents", "metadatas"])
    assert data["documents"] == ["x", "y", "z"] and data["metadatas"] == [{"source": "s"}, {}, {"source": "s"}]


def test_large_collection_search_list_and_delete(tmp_path):
    n = 33_000
    e = engine(tmp_path)
    fill(e, n)   # the old single-request reads failed here with "too many SQL variables"

    docs, metas = e._bm25_search("zebra", top_n=3)
    assert docs == [f"chunk {n - 1} zebra"] and metas == [{"source": f"s{(n - 1) % 7}"}]

    listed = {d["source"]: d["chunk_count"] for d in e.list_documents()}
    assert sum(listed.values()) == n and len(listed) == 7

    e.delete_document("s0")
    assert e.collection.count() == n - listed["s0"]
    assert "s0" not in {d["source"] for d in e.list_documents()}
