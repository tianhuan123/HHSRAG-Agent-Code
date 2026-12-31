from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from Application.backend.schemas import QueryRequest, ConfigRequest
from Application.backend.service import HHSQAService


app = FastAPI(
    title="HHS-QA Backend",
    description="Backend service for Hypergraph Retrieval-Augmented Generation Question Answering System V1.0",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = HHSQAService()


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "HHS-QA Backend is running.",
    }


@app.get("/status")
def get_status():
    return service.get_status()


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    return await service.upload_file(file)


@app.post("/build")
def build_knowledge_base():
    return service.build_knowledge_base()


@app.post("/query")
def query(request: QueryRequest):
    return service.query(request.model_dump())


@app.post("/config")
def update_config(request: ConfigRequest):
    return service.update_config(request.model_dump())