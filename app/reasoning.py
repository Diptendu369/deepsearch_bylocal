# Multi-step reasoning logic
from llama_cpp import Llama
from typing import List, Dict

# ----------------------------
# Load LLM
# ----------------------------
# Make sure you have a local LLaMA model file (e.g., "models/llama-7b.ggml.q4_0.bin")
llm = Llama(model_path="models/llama-7b.ggml.q4_0.bin")

# ----------------------------
# Generate answer from retrieved chunks
# ----------------------------
def generate_answer(query: str, retrieved_docs: List[Dict], max_tokens: int = 300) -> str:
    """
    query: user query
    retrieved_docs: list of dicts {'text':..., 'metadata':...}
    returns: generated answer string
    """
    # Combine retrieved text
    context = "\n\n".join([doc['text'] for doc in retrieved_docs])
    
    # Prompt construction
    prompt = f"""
You are a research assistant. Answer the following query using the context below. 
If the answer is not present in the context, respond with "Information not available."

Query: {query}

Context:
{context}

Answer in a clear and concise manner, showing reasoning steps if needed.
"""
    # Generate answer
    response = llm(prompt=prompt, max_tokens=max_tokens)
    
    return response['choices'][0]['text'].strip()

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    query = "What is machine learning?"
    retrieved_docs = [
        {"text": "Machine learning is a subset of AI where computers learn from data.", "metadata": {}},
        {"text": "It involves training algorithms to make predictions or decisions.", "metadata": {}}
    ]
    
    answer = generate_answer(query, retrieved_docs)
    print("Answer:\n", answer)
