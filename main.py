import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from config import CATEGORIES, CATEGORY_DESCRIPTIONS
from ml_model import train_model
from schemas import ClassifyRequest, TicketResult
from ml_model import predict_local
from llm_service import predict_live

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(app: FastAPI):
    train_model()
    yield

app = FastAPI(
    title="AI Ticket Classification Assistant",
    description="Classifies customer support tickets into 10 categories.",
    version="1.0.0",
    lifespan=lifespan
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    return {"status": "running", "categories": len(CATEGORIES)}

@app.get("/api/categories")
def categories():
    return [{"name": name, "description": CATEGORY_DESCRIPTIONS[name]}
            for name in CATEGORIES]

@app.post("/api/classify", response_model=TicketResult)
def classify(request: ClassifyRequest):
    mode = request.mode or os.getenv("LLM_MODE", "local").lower()
    try:
        if mode == "live":
            return predict_live(request.ticket, request.prompt_version)
        category, confidence = predict_local(request.ticket)
        # Extractive summary: preserves customer wording rather than inventing resolution.
        summary = request.ticket.strip()
        if len(summary) > 240:
            summary = summary[:237].rsplit(" ", 1)[0] + "..."
        return TicketResult(
            category=category,
            summary=summary,
            confidence=confidence,
            rationale=f"The local TF-IDF and Logistic Regression model matched this ticket most strongly to {category.replace('_', ' ')}.",
            model_used="TF-IDF + Logistic Regression"
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Classification failed. Check the server terminal.")

@app.get("/api/evaluate")
def evaluate():
    from evaluate import run_evaluation
    return run_evaluation(save_files=True)

@app.get("/api/sample-tickets")
def sample_tickets():
    import pandas as pd
    from config import DATA_PATH
    df = pd.read_csv(DATA_PATH)
    dev = df[df["split"].str.lower() == "dev"].head(5)
    return [{"ticket": r.ticket, "category": r.expected_category}
            for r in dev.itertuples(index=False)]
