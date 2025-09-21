# import faiss
# import numpy as np
# from typing import List, Dict, Tuple

# class VectorStore:
#     def __init__(self, embedding_dim: int = 384):
#         """
#         Initialize FAISS index and metadata store.
#         """
#         self.index = faiss.IndexFlatL2(embedding_dim)
#         self.metadata_store: List[Dict] = []

#     def add_embeddings(self, embeddings: List[Dict]):
#         """
#         Add embeddings and store metadata.

#         embeddings: List of dicts like
#             {
#                 'text': 'original text',
#                 'embedding': [...],
#                 'metadata': {...}
#             }
#         """
#         vectors = np.array([e['embedding'] for e in embeddings]).astype("float32")
#         self.index.add(vectors)
#         self.metadata_store.extend([{"text": e["text"], "metadata": e.get("metadata", {})} for e in embeddings])

#     def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[str, Dict, float]]:
#         """
#         Search top_k closest embeddings.
#         Returns: List of (text, metadata, distance)
#         """
#         query_vector = np.array([query_embedding]).astype("float32")
#         distances, indices = self.index.search(query_vector, top_k)

#         results = []
#         for idx, dist in zip(indices[0], distances[0]):
#             if idx < len(self.metadata_store):  # safety check
#                 meta = self.metadata_store[idx]
#                 results.append((meta["text"], meta["metadata"], float(dist)))

#         return results


from typing import List, Dict, Tuple
import numpy as np

class VectorStore:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.embeddings: List[Dict] = []

    def add_embeddings(self, embeddings: List[Dict]):
        # Each embedding dict should have 'embedding' (list/array), 'text', and 'metadata'
        self.embeddings.extend(embeddings)

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict]:
        if not self.embeddings:
            return []
        # Convert query_embedding to numpy array
        query_vec = np.array(query_embedding)
        # Calculate cosine similarity with all stored embeddings
        scores = []
        for doc in self.embeddings:
            doc_vec = np.array(doc["embedding"])
            # Avoid division by zero
            if np.linalg.norm(query_vec) == 0 or np.linalg.norm(doc_vec) == 0:
                similarity = 0.0
            else:
                similarity = np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
            scores.append((similarity, doc))
        # Sort by similarity, descending
        scores.sort(key=lambda x: x[0], reverse=True)
        # Return top_k documents (only the doc part)
        return [doc for _, doc in scores[:top_k]]