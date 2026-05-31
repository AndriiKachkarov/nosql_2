# scripts/06_hybrid_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10  # fetch wider to allow RRF to re-rank
FINAL_K = 5  # final number of results to display

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ── Build BM25 index ────────────────────────────────────────────────────────

print("Building BM25 index...")
corpus = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)
print(f"BM25 index built over {len(tokenized_corpus)} documents")


# ── Search functions ─────────────────────────────────────────────────────────

def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Return top-k (index, score) pairs from BM25 search."""
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Return top-k (index, score) pairs from Pinecone vector search."""
    q_vec = model.encode(query, normalize_embeddings=True).tolist()
    results = index.query(vector=q_vec, top_k=top_k, include_metadata=True)
    pairs = []
    for match in results["matches"]:
        # Extract index from id "paper_{i}"
        idx = int(match["id"].split("_")[1])
        pairs.append((idx, float(match["score"])))
    return pairs


def rrf(ranked_lists: list[list[tuple[int, float]]], k: int = 60,
        top_k: int = FINAL_K) -> list[tuple[int, float]]:
    """
    Reciprocal Rank Fusion: combine multiple ranked lists.
    RRF score for document d = sum over all lists of 1 / (k + rank_in_list).
    """
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked_list, 1):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (k + rank)

    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs[:top_k]


def hybrid_search(query: str, rrf_k: int = 60) -> list[tuple[int, float]]:
    """Combine BM25 and vector search results using RRF."""
    bm25_results = bm25_search(query)
    vec_results = vector_search(query)
    return rrf([bm25_results, vec_results], k=rrf_k, top_k=FINAL_K)


# ── Display helpers ──────────────────────────────────────────────────────────

def display_results(results: list[tuple[int, float]], method: str, query: str):
    """Pretty-print search results."""
    print(f"\n  --- {method} ---")
    print(f"  Query: \"{query}\"")
    for rank, (idx, score) in enumerate(results, 1):
        row = df.iloc[idx]
        print(f"    [{rank}] Score: {score:.4f} | {row['title'][:80]}")
        print(f"         Category: {row['category']} | Year: {row['year']}")


# ── Run demo queries ─────────────────────────────────────────────────────────

queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]

for query in queries:
    print(f"\n{'=' * 80}")
    print(f"  QUERY: \"{query}\"")
    print(f"{'=' * 80}")

    bm25_res = bm25_search(query, TOP_K)
    vec_res = vector_search(query, TOP_K)
    hybrid_res = hybrid_search(query)

    display_results(bm25_res[:FINAL_K], "BM25", query)
    display_results(vec_res[:FINAL_K], "Vector (Pinecone)", query)
    display_results(hybrid_res, "Hybrid (RRF, k=60)", query)

    # Check for unique documents in hybrid results
    bm25_ids = {idx for idx, _ in bm25_res[:FINAL_K]}
    vec_ids = {idx for idx, _ in vec_res[:FINAL_K]}
    hybrid_ids = {idx for idx, _ in hybrid_res}

    unique_in_hybrid = hybrid_ids - (bm25_ids | vec_ids)
    if unique_in_hybrid:
        print(f"\n  Documents unique to hybrid (not in individual top-{FINAL_K}): {unique_in_hybrid}")
    else:
        print(f"\n  All hybrid top-{FINAL_K} documents appear in at least one individual method's top-{FINAL_K}.")


# ── RRF parameter sensitivity analysis ───────────────────────────────────────

print(f"\n{'=' * 80}")
print("  RRF Parameter Sensitivity: k=1 vs k=60")
print(f"{'=' * 80}")

test_query = "BERT fine-tuning"
bm25_res = bm25_search(test_query)
vec_res = vector_search(test_query)

rrf_k1 = rrf([bm25_res, vec_res], k=1, top_k=FINAL_K)
rrf_k60 = rrf([bm25_res, vec_res], k=60, top_k=FINAL_K)

print(f"\n  Query: \"{test_query}\"")
print(f"\n  RRF with k=1 (aggressive — top-ranked items dominate):")
for rank, (idx, score) in enumerate(rrf_k1, 1):
    print(f"    [{rank}] RRF Score: {score:.6f} | {df.iloc[idx]['title'][:70]}")

print(f"\n  RRF with k=60 (smooth — more even weight distribution):")
for rank, (idx, score) in enumerate(rrf_k60, 1):
    print(f"    [{rank}] RRF Score: {score:.6f} | {df.iloc[idx]['title'][:70]}")

k1_ids = [idx for idx, _ in rrf_k1]
k60_ids = [idx for idx, _ in rrf_k60]
print(f"\n  k=1 top-{FINAL_K} indices:  {k1_ids}")
print(f"  k=60 top-{FINAL_K} indices: {k60_ids}")
print(f"  Same ranking: {k1_ids == k60_ids}")
