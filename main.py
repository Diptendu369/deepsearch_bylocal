from fastapi import FastAPI
from app.routes import router
# from app.routes import query_routes

app = FastAPI()

# Include routers
app.include_router(router, prefix="/query", tags=["Query"])

@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.get("/")
def read_root():
    return {"message": "Deep Researcher API is running."}