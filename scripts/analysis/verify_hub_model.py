import numpy as np
from sentence_transformers import SentenceTransformer

HUB = "sindhisalam/minilm-contracts-ft"
LOCAL = "models/minilm-contracts-ft"
texts = ["Which state's or country's law governs this contract?",
         "This Agreement is to be construed according to the laws of the State of Illinois."]
a = SentenceTransformer(LOCAL).encode(texts, normalize_embeddings=True)
b = SentenceTransformer(HUB).encode(texts, normalize_embeddings=True)
print("dimension:", b.shape[1], "| max absolute difference local vs hub:", float(np.abs(a - b).max()))