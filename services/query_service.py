from typing import List, Dict
from sentence_transformers import SentenceTransformer
from services.vector_store import VectorStore
import os

class QueryService:
    def __init__(self, embedding_model_path: str, llm_model_path: str):
        self.embedding_model = SentenceTransformer(embedding_model_path)
        self.vector_store = VectorStore(
            embedding_dim=self.embedding_model.get_sentence_embedding_dimension()
        )
        # For now, we'll use a simple text-based response instead of loading a large LLM
        # This avoids memory issues and model download requirements
        self.llm_model_path = llm_model_path

    def run_query(self, query: str, top_k: int = 3):
        print(f"🔍 Processing query: '{query}' with top_k={top_k}")
        
        # Embed the query
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        print(f"📊 Query embedding generated with dimension: {len(query_embedding)}")
        
        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)
        print(f"🔎 Found {len(results)} results from vector store")
        
        if not results or len(results) == 0:
            return "No relevant documents found."
        
        # Extract text from results - handle the dict format from our vector store
        context_parts = []
        for i, doc in enumerate(results):
            if isinstance(doc, dict) and "text" in doc:
                context_parts.append(f"Document {i+1}: {doc['text'][:500]}...")  # Limit context length
                print(f"📄 Document {i+1} text preview: {doc['text'][:100]}...")
            else:
                print(f"⚠️ Unexpected document format: {type(doc)}")
        
        if not context_parts:
            return "Found documents but could not extract text content."
        
        # For now, return a simple concatenated response instead of using LLM
        # This ensures the system works without requiring large model downloads
        context = "\n\n".join(context_parts)
        
        # Simple rule-based response generation
        response = f"Based on the retrieved documents, here are the relevant excerpts for your query '{query}':\n\n{context}"
        
        return response

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    service = QueryService(embedding_model_path="all-MiniLM-L6-v2", llm_model_path="models/llm")
    print(service.run_query("What is deep learning?", top_k=3))