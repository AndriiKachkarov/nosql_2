# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 200
CHUNK_SIZE_WORDS = 50
OVERLAP_WORDS = 10
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


# ── Chunking strategies ─────────────────────────────────────────────────────

def fixed_size_chunking(text: str, chunk_size: int = CHUNK_SIZE_WORDS,
                        overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into fixed-size word chunks with overlap."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def semantic_chunking(text: str, max_words: int = CHUNK_SIZE_WORDS) -> list[str]:
    """Split text into chunks by sentences, accumulating until max_words is reached."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_word_count + sentence_words > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ── Select 30 papers with the longest abstracts ─────────────────────────────

df.loc[:, "abstract_len"] = df["abstract"].str.len()
long_papers = df.nlargest(30, "abstract_len").reset_index(drop=True)
print(f"Selected {len(long_papers)} papers with longest abstracts")
print(f"Abstract length range: {long_papers['abstract_len'].min()} - {long_papers['abstract_len'].max()} chars")


# ── Prepare chunks for both strategies ───────────────────────────────────────

def prepare_chunks(papers_df, chunking_fn, strategy_name):
    """Prepare chunk records for a given chunking strategy."""
    all_chunks = []
    for idx, row in papers_df.iterrows():
        text = row["abstract"]
        chunks = chunking_fn(text)
        for chunk_num, chunk_text in enumerate(chunks):
            all_chunks.append({
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "chunk_text": chunk_text,
                "chunk_num": chunk_num,
                "year": int(row["year"]),
                "category": str(row["category"]),
            })
    print(f"  {strategy_name}: {len(all_chunks)} chunks from {len(papers_df)} papers")
    return all_chunks


print("\nPreparing chunks...")
fixed_chunks = prepare_chunks(long_papers, fixed_size_chunking, "Fixed-size")
semantic_chunks = prepare_chunks(long_papers, semantic_chunking, "Semantic")


# ── Helper: create index, embed, upsert, search, then delete ────────────────

def create_and_populate_index(index_name, chunks, strategy_label):
    """Create a Pinecone index, embed and upsert chunks, run search, return results."""
    # Delete index if it already exists
    existing = [idx.name for idx in pc.list_indexes()]
    if index_name in existing:
        print(f"\n  Deleting existing index '{index_name}'...")
        pc.delete_index(index_name)
        time.sleep(10)

    # Create index
    print(f"  Creating index '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=VECTOR_DIM,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(index_name).status["ready"]:
        print("  Waiting for index to be ready...")
        time.sleep(5)

    idx = pc.Index(index_name)

    # Embed all chunk texts (title [SEP] chunk_text)
    texts = [f"{c['title']} [SEP] {c['chunk_text']}" for c in chunks]
    print(f"  Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True,
                              normalize_embeddings=True)

    # Upsert in batches
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"  Uploading {strategy_label}"):
        batch_end = min(i + BATCH_SIZE, len(chunks))
        vectors = []
        for j in range(i, batch_end):
            c = chunks[j]
            vectors.append({
                "id": f"chunk_{j}",
                "values": embeddings[j].tolist(),
                "metadata": {
                    "arxiv_id": c["arxiv_id"],
                    "title": c["title"],
                    "chunk_text": c["chunk_text"][:500],
                    "chunk_num": c["chunk_num"],
                    "year": c["year"],
                    "category": c["category"],
                },
            })
        idx.upsert(vectors=vectors)

    time.sleep(5)
    stats = idx.describe_index_stats()
    print(f"  Index '{index_name}' — total vectors: {stats.total_vector_count}")

    return idx, embeddings


def search_chunks(idx, strategy_label, queries):
    """Run search queries against a chunk index and print results."""
    print(f"\n{'=' * 80}")
    print(f"  Search Results — {strategy_label}")
    print(f"{'=' * 80}")

    for query in queries:
        q_vec = model.encode(query, normalize_embeddings=True).tolist()
        results = idx.query(vector=q_vec, top_k=TOP_K, include_metadata=True)

        print(f"\n  Query: \"{query}\"")
        for i, match in enumerate(results["matches"], 1):
            meta = match["metadata"]
            print(f"    [{i}] Score: {match['score']:.4f}")
            print(f"        Title: {meta['title']}")
            print(f"        Chunk #{meta['chunk_num']}: {meta['chunk_text'][:150]}...")


# ── Process both strategies (Pinecone Starter: up to 5 indexes) ──────────────

test_queries = [
    "teaching machines to recognize objects in pictures",
    "reinforcement learning for game playing",
    "natural language understanding and text generation",
]

# Fixed-size chunking
print(f"\n{'=' * 80}")
print("  FIXED-SIZE CHUNKING")
print(f"{'=' * 80}")
fixed_idx, _ = create_and_populate_index("arxiv-chunks-fixed", fixed_chunks, "Fixed-size")
search_chunks(fixed_idx, "Fixed-size Chunking", test_queries)

# Semantic chunking
print(f"\n{'=' * 80}")
print("  SEMANTIC CHUNKING")
print(f"{'=' * 80}")
semantic_idx, _ = create_and_populate_index("arxiv-chunks-semantic", semantic_chunks, "Semantic")
search_chunks(semantic_idx, "Semantic Chunking", test_queries)

print("\nDone. Chunk indexes 'arxiv-chunks-fixed' and 'arxiv-chunks-semantic' are available in Pinecone Console.")
