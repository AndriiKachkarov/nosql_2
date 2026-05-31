# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone recommends batches up to 200 vectors

# Initialize client
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Create index if it does not exist
existing_indexes = [idx.name for idx in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    print(f"Creating index '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # Wait for the index to be ready
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        print("Waiting for index to be ready...")
        time.sleep(5)
    print("Index is ready.")
else:
    print(f"Index '{INDEX_NAME}' already exists.")

index = pc.Index(INDEX_NAME)

# Load data
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
print(f"Loaded {len(df)} records and {embeddings.shape[0]} embeddings")

assert len(df) == embeddings.shape[0], "Mismatch between records and embeddings count"

# Upsert data in batches
total_upserted = 0
for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Uploading to Pinecone"):
    batch_end = min(i + BATCH_SIZE, len(df))
    vectors = []
    for j in range(i, batch_end):
        row = df.iloc[j]
        vectors.append({
            "id": f"paper_{j}",
            "values": embeddings[j].tolist(),
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"])[:500],
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"]),
            },
        })
    index.upsert(vectors=vectors)
    total_upserted += len(vectors)

print(f"\nTotal vectors upserted: {total_upserted}")

# Verify index stats
time.sleep(5)  # allow time for indexing
stats = index.describe_index_stats()
print(f"Index stats — total vectors: {stats.total_vector_count}")
