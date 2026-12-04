"""Is the reranker worth it on a second dataset? FiQA, with the rules fixed before running.

On SciFact, with the chosen embedding model, vector search alone found a right abstract as often
as the app's call on the test claims, and more often on the training claims, at a 30th of the
time. The reranker was trained on everyday web questions, so it may do better on questions that
people actually ask. FiQA's questions come from a finance forum. FiQA played no part in any choice
so far, apart from the embedding model check (vector search only).

Rules, fixed before running:
- Index: every non-empty FiQA passage, one passage each, embedded with the app's model
  (bge-small-en-v1.5) and stored in ChromaDB as the app stores them.
- Questions: the 648 test questions.
- Two paths on the same index:
    app     the app's default call: 9 vector + 9 BM25 candidates, put in order by the app's
            reranker (ms-marco-MiniLM-L-6-v2), 3 passages returned. The confidence cut-off is
            switched off: FiQA has no questions without an answer, so the cut-off cannot be
            judged here.
    vector  the 3 passages nearest by cosine similarity. No BM25, no reranker.
- Measure: Hit@3, a right passage among the ones returned. Per question, vector minus app, with a
  paired 95% bootstrap interval (5,000 draws, seed 0), as for SciFact.
- Decision:
    interval entirely above 0  vector search alone is better on a second dataset too. The app's
                               default becomes vector search alone, with the similarity cut-off
                               chosen on SciFact (`evaluation.dense_cutoff`); the reranker stays
                               as an option.
    interval entirely below 0  the reranker pays for itself on real questions. It stays the default.
    interval includes 0        no clear difference. The reranker stays the default: no change
                               without evidence.
- Run once. Recorded, but not used in the decision: time per question for each path, how many app
  calls return fewer than 3 passages, the share of questions with a right passage among the app's
  candidates (the most the reranker could reach), and vector search's Hit@3 next to the exact
  search in `evaluation.embedder_choice` (ChromaDB's search is approximate).

    python -m evaluation.reranker_fiqa            # about 35 min on a laptop CPU, 25 of them embedding
    python -m evaluation.reranker_fiqa --saved    # recompute from the saved per-question results

Passage vectors are kept in ~/.cache/rag-case-study/ so that a second run does not embed again.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_engine import EMBEDDERS, RERANKER, RAGEngine, load_reranker  # noqa: E402

from evaluation.compare import paired_bootstrap  # noqa: E402
from evaluation.cutoff_tuning import add_passages  # noqa: E402
from evaluation.retrieval_eval import DATASETS, load  # noqa: E402

EMBEDDER = "bge-small-en-v1.5"
TOP_K = 3
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "reranker_fiqa.json"
OUT_ROWS = OUT_DIR / "reranker_fiqa_per_question.csv"
CACHE_DIR = Path.home() / ".cache" / "rag-case-study"


def passages(corpus: pd.DataFrame) -> tuple[list[str], list[str]]:
    texts = [(t + "\n" + b).strip() for t, b in zip(corpus["title"].fillna("").astype(str),
                                                    corpus["text"].fillna("").astype(str))]
    ids = corpus["_id"].astype(str).tolist()
    keep = [i for i, t in enumerate(texts) if t]
    return [ids[i] for i in keep], [texts[i] for i in keep]


def embeddings(engine: RAGEngine, ids: list[str], texts: list[str]) -> tuple[np.ndarray, float]:
    """Passage vectors, from the cache when the same passages were embedded before."""
    spec = EMBEDDERS[EMBEDDER]
    name = f"fiqa_{DATASETS['fiqa']['corpus'][1][:8]}_{EMBEDDER}_{spec['revision'][:8]}"
    vec_file, id_file = CACHE_DIR / f"{name}.npy", CACHE_DIR / f"{name}_ids.json"
    if vec_file.exists() and id_file.exists() and json.loads(id_file.read_text()) == ids:
        return np.load(vec_file), 0.0
    t0 = time.time()
    emb = engine.embed_passages(texts)
    minutes = round((time.time() - t0) / 60, 1)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vec_file, emb)
    id_file.write_text(json.dumps(ids))
    return emb, minutes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--saved", action="store_true",
                        help="recompute from the saved per-question results (timings kept from the run)")
    args = parser.parse_args()
    if args.saved:
        rows = pd.read_csv(OUT_ROWS, dtype={"query_id": str})
        before = json.loads(OUT_JSON.read_text())
        report(rows, before["passages"], before["timing"], OUT_JSON)
        return

    corpus, questions, relevant = load("fiqa", "test")
    ids, texts = passages(corpus)
    print(f"fiqa: {len(texts)} passages, {len(questions)} test questions", flush=True)
    spec = EMBEDDERS[EMBEDDER]
    embedder = SentenceTransformer(spec["repo"], revision=spec["revision"], device="cpu")

    t_start = time.time()
    rows, ms_app, ms_vec = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        engine = RAGEngine(db_path=tmp, collection_name="fiqa", embedding_model=embedder,
                           reranker=load_reranker(), embedder=EMBEDDER)
        emb, embed_minutes = embeddings(engine, ids, texts)
        print(f"passages embedded ({embed_minutes} min; 0 = from cache)", flush=True)
        add_passages(engine, ids, texts, emb)
        engine._bm25_search("warm up", top_n=1)   # builds the BM25 index once, outside the timings
        print(f"index ready, {time.time() - t_start:.0f} s", flush=True)

        for n, (qid, q) in enumerate(questions.items(), 1):
            right = {d for d, g in relevant[qid].items() if g > 0}

            t0 = time.perf_counter()
            _, metas = engine.retrieve(q, top_k=TOP_K, confidence_threshold=0.0)
            ms_app.append((time.perf_counter() - t0) * 1000)
            app = [m["source"] for m in metas]

            t0 = time.perf_counter()
            q_emb = engine.embed_query(q)
            res = engine.collection.query(query_embeddings=q_emb.tolist(), n_results=TOP_K, include=[])
            ms_vec.append((time.perf_counter() - t0) * 1000)
            vec = res["ids"][0]

            # The app's candidates (outside the timings): 9 nearest + 9 BM25.
            near = engine.collection.query(query_embeddings=q_emb.tolist(), n_results=TOP_K * 3,
                                           include=[])["ids"][0]
            _, bm25 = engine._bm25_search(q, top_n=TOP_K * 3)
            pool = set(near) | {m["source"] for m in bm25}

            rows.append({"query_id": qid,
                         "app_hit3": int(bool(right & set(app))), "app_passages": len(app),
                         "vector_hit3": int(bool(right & set(vec))),
                         "right_in_app_candidates": int(bool(right & pool)),
                         "app": " ".join(app), "vector": " ".join(vec)})
            if n % 100 == 0:
                print(f"{n} questions, {time.time() - t_start:.0f} s", flush=True)

    rows = pd.DataFrame(rows)
    rows.to_csv(OUT_ROWS, index=False)
    timing = {"minutes_to_embed_passages": embed_minutes,
              "app_ms_per_question_median": round(statistics.median(ms_app), 1),
              "vector_ms_per_question_median": round(statistics.median(ms_vec), 1),
              "minutes": round((time.time() - t_start) / 60, 1)}
    report(rows, len(texts), timing, OUT_JSON)


def report(rows: pd.DataFrame, n_passages: int, timing: dict, out_json: Path) -> None:
    mean, low, high = paired_bootstrap((rows["vector_hit3"] - rows["app_hit3"]).to_numpy(dtype=float))
    if low > 0:
        decision = "vector search alone becomes the default"
    elif high < 0:
        decision = "the reranker stays the default (it is better)"
    else:
        decision = "the reranker stays the default (no clear difference)"

    exact = pd.read_csv(OUT_DIR / "embedder_choice_per_question_fiqa.csv", dtype={"query_id": str})
    exact = exact[(exact.model == EMBEDDER) & (exact.split == "test")].set_index("query_id")["hit3"]
    result = {
        "dataset": "fiqa", "split": "test", "questions": len(rows), "passages": n_passages,
        "embedder": [EMBEDDERS[EMBEDDER]["repo"], EMBEDDERS[EMBEDDER]["revision"]],
        "reranker": list(RERANKER),
        "hit@3": {"app": round(float(rows["app_hit3"].mean()), 4),
                  "vector": round(float(rows["vector_hit3"].mean()), 4)},
        "difference_vector_minus_app": {"difference": round(mean, 4),
                                        "interval_95": [round(low, 4), round(high, 4)]},
        "decision": decision,
        "for_the_record": {
            "right_passage_among_app_candidates": round(float(rows["right_in_app_candidates"].mean()), 4),
            "app_calls_with_fewer_than_3_passages": int((rows["app_passages"] < TOP_K).sum()),
            "vector_hit@3_exact_search": round(float(exact.loc[rows["query_id"]].mean()), 4),
            "questions_where_chromadb_and_exact_differ":
                int((exact.loc[rows["query_id"]].to_numpy() != rows["vector_hit3"].to_numpy()).sum()),
            "both_right": int(((rows.vector_hit3 == 1) & (rows.app_hit3 == 1)).sum()),
            "only_vector_right": int(((rows.vector_hit3 == 1) & (rows.app_hit3 == 0)).sum()),
            "only_app_right": int(((rows.vector_hit3 == 0) & (rows.app_hit3 == 1)).sum()),
            "neither_right": int(((rows.vector_hit3 == 0) & (rows.app_hit3 == 0)).sum()),
        },
        "timing": timing,
    }
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
