"""FastAPI entry point for MedFunction (Infant FFR Denoising & Multi-Domain Neurodevelopmental Reporting)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from api.routes import chat, predict
from api.state import get_services, init_services

API_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_services()
    yield


app = FastAPI(
    title="FFR MedFunction",
    description=(
        "Infant FFR V176 Diffusion Denoising & Multi-Domain Early Language, Cognition, "
        "Memory, and Communication Outcome Prediction with RAG Medical Reporting"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(API_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(API_DIR / "templates"))

app.include_router(predict.router)
app.include_router(chat.router)


@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
async def health():
    svc = get_services()
    return {
        "status": "ok",
        "model": svc.model_info,
        "pathway_mapper_available": svc.pathway_mapper.available,
        "rag_backend": svc.retriever.backend,
        "rag_chunks": len(svc.retriever.chunks),
        "llm_model": svc.cfg.llm_model,
        "llm_enabled": svc.cfg.llm_enabled,
    }
