# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_parquet(INPUT_FILE)
print(f"Loaded {len(df)} records from {INPUT_FILE}")

# Prepare texts: title [SEP] abstract (required format for specter2)
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

# Load the embedding model
print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

# Encode all texts into embeddings
print(f"Encoding {len(texts)} texts (batch_size={BATCH_SIZE})...")
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)

# Print summary statistics
print(f"\nTotal texts encoded: {embeddings.shape[0]}")
print(f"Embedding dimension: {embeddings.shape[1]}")
print(f"Norm of first embedding: {np.linalg.norm(embeddings[0]):.6f}")

# Save embeddings
np.save(OUTPUT_FILE, embeddings)
print(f"\nEmbeddings saved to {OUTPUT_FILE}")
