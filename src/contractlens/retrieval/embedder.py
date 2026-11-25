from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, name=DEFAULT_MODEL):
        self.name = name
        self.model = SentenceTransformer(name)

    def encode(self, texts, batch_size=64, show_progress=False):
        # normalized vectors: dot product == cosine similarity
        return self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )