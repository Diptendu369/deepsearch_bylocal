from fastapi import APIRouter, UploadFile, File, Form
from services.document_service import DocumentService
from services.query_service import QueryService
from services.vector_store import VectorStore
from pathlib import Path

router = APIRouter()

# Create shared VectorStore instance - this is the key fix!
vector_store = VectorStore(embedding_dim=384)

# Initialize services with shared vector store
document_service = DocumentService(embedding_model_path="all-MiniLM-L6-v2")
document_service.vector_store = vector_store

query_service = QueryService(embedding_model_path="all-MiniLM-L6-v2", llm_model_path="microsoft/DialoGPT-medium")
query_service.vector_store = vector_store

@router.get("/")
def read_root():
    return {"message": "Deep Researcher API is running."}

@router.post("/upload/")
async def upload_document(file: UploadFile = File(...)):
    try:
        # Ensure data directory exists
        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)

        file_path = data_dir / file.filename
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Process and index the document
        document_service.process_document(str(file_path))

        # Debug: Check if embeddings were added
        print(f" Vector store now has {len(vector_store.embeddings)} embeddings")

        return {"status": "success", "message": f"File {file.filename} indexed"}
    except Exception as e:
        print(f" Upload error: {str(e)}")
        return {"status": "error", "message": str(e)}

@router.post("/query/")
async def query_research(query: str = Form(...), top_k: int = Form(3)):
    try:
        # Debug: Check vector store state
        print(f" Querying with {len(vector_store.embeddings)} embeddings available")

        answer = query_service.run_query(query, top_k=top_k)
        return {"query": query, "answer": answer}
    except Exception as e:
        print(f" Query error: {str(e)}")
        return {"status": "error", "message": str(e)}

@router.get("/debug/state")
def debug_state():
    try:
        count = len(vector_store.embeddings)
        sources = []
        for doc in vector_store.embeddings[:5]:
            src = (doc.get("metadata") or {}).get("source")
            text_len = len(doc.get("text", ""))
            sources.append({"source": src, "text_len": text_len})
        return {"embedding_count": count, "samples": sources}
    except Exception as e:
        return {"status": "error", "message": str(e)}