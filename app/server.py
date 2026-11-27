"""S6 : API FastAPI + interface web de DarijaIdiom-QA.

Lancer (depuis le dossier du projet) :
    python -X utf8 -m uvicorn app.server:app --port 8000
puis ouvrir http://localhost:8000 . Le chargement des modèles prend ~15 s au démarrage (GPU).

Routes :
    GET  /                    interface web
    POST /api/ask             {"question": "...", "intent": null | "meaning" | "usage" | "origin",
                               "entry_id": null | "BPM-007"} -> réponse complète
    GET  /api/proverbes       les 91 proverbes du livre (pour parcourir)
    GET  /api/health          état du serveur
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.pipeline import THRESHOLD, DarijaQA

STATIC = Path(__file__).resolve().parent / "static"
state = {}


@asynccontextmanager
async def lifespan(_):
    state["qa"] = DarijaQA()
    yield
    state.clear()


app = FastAPI(title="DarijaIdiom-QA", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    entry_id: str | None = None
    intent: Literal["meaning", "usage", "origin"] | None = None   # None : détection automatique


@app.post("/api/ask")
def ask(body: Ask):
    qa = state["qa"]
    if body.entry_id is not None and body.entry_id not in qa.entries:
        raise HTTPException(404, "proverbe inconnu")
    return qa.ask(body.question, body.entry_id, body.intent)


@app.get("/api/proverbes")
def proverbes():
    qa = state["qa"]
    return [qa.card(i) for i in sorted(qa.entries)]


@app.get("/api/health")
def health():
    qa = state.get("qa")
    return {"ok": qa is not None, "proverbes": len(qa.entries) if qa else 0, "seuil": THRESHOLD,
            "chargement_s": round(qa.load_secs, 1) if qa else None}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# Calligraphies : non versionnées (droit d'auteur) ; voir src/extract_calligraphy.py. Sans elles, l'interface les masque.
app.mount("/calligraphy", StaticFiles(directory=STATIC / "calligraphy", check_dir=False), name="calligraphy")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
