# # Local embedding generation
# from sentence_transformers import SentenceTransformer
# from typing import List, Dict

# # ----------------------------
# # Load embedding model
# # ----------------------------
# # You can change model to a larger one if needed
# model_name = "all-MiniLM-L6-v2"
# model = SentenceTransformer(model_name)

# # ----------------------------
# # Get embedding for single text
# # ----------------------------
# def get_embedding(text: str) -> List[float]:
#     return model.encode(text).tolist()

# # ----------------------------
# # Embed multiple documents/chunks
# # ----------------------------
# def embed_documents(chunks: List[str], metadata_list: List[Dict] = None) -> List[Dict]:
#     """
#     Input:
#         chunks: List of text chunks
#         metadata_list: List of dictionaries corresponding to each chunk (optional)
#     Output:
#         List of dicts: [{'text': ..., 'embedding': ..., 'metadata': {...}}, ...]
#     """
#     embeddings = model.encode(chunks)
    
#     results = []
#     for i, emb in enumerate(embeddings):
#         entry = {
#             "text": chunks[i],
#             "embedding": emb.tolist() if hasattr(emb, "tolist") else emb,
#             "metadata": metadata_list[i] if metadata_list else {}
#         }
#         results.append(entry)
    
#     return results

# # ----------------------------
# # Example usage
# # ----------------------------
# if __name__ == "__main__":
#     sample_chunks = [
#         "Machine learning is a branch of AI that focuses on building systems that learn from data.",
#         "Natural language processing helps machines understand human language."
#     ]
    
#     embedded = embed_documents(sample_chunks)
#     for i, doc in enumerate(embedded):
#         print(f"--- Document {i+1} ---")
#         print("Text:", doc["text"])
#         print("Embedding length:", len(doc["embedding"]))
#         print("Metadata:", doc["metadata"])
#         print()


# Local embedding generation
from sentence_transformers import SentenceTransformer
from typing import List, Dict

# ----------------------------
# Load embedding model
# ----------------------------
# You can change model to a larger one if needed
model_name = "all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

# ----------------------------
# Get embedding for single text
# ----------------------------
def get_embedding(text: str) -> List[float]:
    # Ensure input is a string and output is a list of floats
    embedding = model.encode([text])
    return embedding[0].tolist() if hasattr(embedding[0], "tolist") else embedding[0]

# ----------------------------
# Embed multiple documents/chunks
# ----------------------------
def embed_documents(chunks: List[str], metadata_list: List[Dict] = None) -> List[Dict]:
    """
    Input:
        chunks: List of text chunks
        metadata_list: List of dictionaries corresponding to each chunk (optional)
    Output:
        List of dicts: [{'text': ..., 'embedding': ..., 'metadata': {...}}, ...]
    """
    if not chunks:
        return []
    embeddings = model.encode(chunks)
    results = []
    for i, emb in enumerate(embeddings):
        entry = {
            "text": chunks[i],
            "embedding": emb.tolist() if hasattr(emb, "tolist") else emb,
            "metadata": metadata_list[i] if metadata_list and i < len(metadata_list) else {}
        }
        results.append(entry)
    return results

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    sample_chunks = [
        "Machine learning is a branch of AI that focuses on building systems that learn from data.",
        "Natural language processing helps machines understand human language."
    ]
    embedded = embed_documents(sample_chunks)
    for i, doc in enumerate(embedded):
        print(f"--- Document {i+1} ---")
        print("Text:", doc["text"])
        print("Embedding length:", len(doc["embedding"]))
        print("Metadata:", doc["metadata"])
        print()