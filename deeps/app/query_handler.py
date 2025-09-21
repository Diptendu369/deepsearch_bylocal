# Handles query pipeline
from fastapi import APIRouter
from services.llm_service import LLMService

router = APIRouter()
llm_service = LLMService()

@router.post("/ask")
def ask_query(query: str):
    response = llm_service.generate(query)
    return {"query": query, "response": response}
