# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


def encode_query(query: str) -> list:
    """Encode a query string into a normalized embedding vector."""
    embedding = model.encode(query, normalize_embeddings=True)
    return embedding.tolist()


def print_results(results, title: str):
    """Pretty-print Pinecone search results."""
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}")
    for i, match in enumerate(results["matches"], 1):
        meta = match["metadata"]
        print(f"\n  [{i}] Score: {match['score']:.4f}")
        print(f"      Title: {meta['title']}")
        print(f"      Category: {meta['category']} | Year: {meta['year']}")
        print(f"      Abstract: {meta['abstract'][:200]}...")


# ── 1. Pure semantic search ─────────────────────────────────────────────────

query1 = "teaching machines to recognize objects in pictures"
print("\n>>> QUERY:", query1)

q_vec = encode_query(query1)
results = index.query(vector=q_vec, top_k=TOP_K, include_metadata=True)
print_results(results, "Pure Semantic Search")


# ── 2. Filtered search ──────────────────────────────────────────────────────

# Filter A: reinforcement learning, last 5 years, category cs.LG
query2 = "reinforcement learning"
print(f"\n>>> QUERY: {query2} (filter: year >= 2021, category = cs.LG)")

q_vec2 = encode_query(query2)
results_a = index.query(
    vector=q_vec2,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "year": {"$gte": 2021},
        "category": {"$eq": "cs.LG"},
    },
)
print_results(results_a, "Filtered Search A: cs.LG, year >= 2021")

# Filter B: older papers (before 2015), any category
print(f"\n>>> QUERY: {query2} (filter: year < 2015)")

results_b = index.query(
    vector=q_vec2,
    top_k=TOP_K,
    include_metadata=True,
    filter={"year": {"$lt": 2015}},
)
print_results(results_b, "Filtered Search B: year < 2015")

print("\n>>> Comparison of filtered results:")
print("Filter A (recent cs.LG) returns papers focused on modern RL techniques,")
print("while Filter B (pre-2015) returns foundational and early RL work.")
print("The semantic relevance is similar, but the context and methods differ significantly.")


# ── 3. Local metric comparison ──────────────────────────────────────────────

print(f"\n{'=' * 80}")
print("  Local Metric Comparison")
print(f"{'=' * 80}")

# Load all embeddings
all_embeddings = np.load("embeddings/embeddings.npy")

# Encode query
query3 = "teaching machines to recognize objects in pictures"
q_emb = model.encode(query3, normalize_embeddings=True)

# Cosine similarity (for normalized vectors, this equals dot product)
cosine_scores = np.dot(all_embeddings, q_emb)
cosine_top_k = np.argsort(cosine_scores)[::-1][:TOP_K]

print(f"\n  Query: \"{query3}\"")
print(f"\n  --- Cosine Similarity (top-{TOP_K}) ---")
for rank, idx in enumerate(cosine_top_k, 1):
    print(f"  [{rank}] Score: {cosine_scores[idx]:.4f} | {df.iloc[idx]['title']}")

# Dot product (same as cosine for normalized vectors)
dot_scores = np.dot(all_embeddings, q_emb)
dot_top_k = np.argsort(dot_scores)[::-1][:TOP_K]

print(f"\n  --- Dot Product (top-{TOP_K}) ---")
for rank, idx in enumerate(dot_top_k, 1):
    print(f"  [{rank}] Score: {dot_scores[idx]:.4f} | {df.iloc[idx]['title']}")

# L2 (Euclidean) distance — lower is better
l2_distances = np.linalg.norm(all_embeddings - q_emb, axis=1)
l2_top_k = np.argsort(l2_distances)[:TOP_K]

print(f"\n  --- L2 Distance (top-{TOP_K}, lower is better) ---")
for rank, idx in enumerate(l2_top_k, 1):
    print(f"  [{rank}] Distance: {l2_distances[idx]:.4f} | {df.iloc[idx]['title']}")

# Summary comparison
print(f"\n  --- Summary ---")
print(f"  Cosine top-{TOP_K} indices: {cosine_top_k.tolist()}")
print(f"  Dot product top-{TOP_K} indices: {dot_top_k.tolist()}")
print(f"  L2 top-{TOP_K} indices: {l2_top_k.tolist()}")

cosine_set = set(cosine_top_k.tolist())
dot_set = set(dot_top_k.tolist())
l2_set = set(l2_top_k.tolist())

print(f"\n  Cosine == Dot Product: {cosine_set == dot_set}")
print(f"  Cosine == L2: {cosine_set == l2_set}")
print(f"  For normalized embeddings, cosine and dot product are mathematically identical.")
print(f"  L2 distance is monotonically related to cosine: L2^2 = 2 - 2*cos(a,b),")
print(f"  so rankings should also match for normalized vectors.")
