"""FastAPI server for the fully local ticket assistant."""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from service import analyze_ticket, get_model_status, train_and_save_model

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Offline AI Ticket Assistant", version="1.0.0")


class TicketRequest(BaseModel):
    ticket: str = Field(min_length=1, max_length=2000)


@app.on_event("startup")
def startup_event():
    # Train once on first launch; subsequent launches load the saved local model.
    train_and_save_model(force=False)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/chat")
def chat(request: TicketRequest):
    try:
        return analyze_ticket(request.ticket)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Keep internal exception details out of the browser response.
        raise HTTPException(
            status_code=500,
            detail="The local classifier could not process this ticket. Check the VS Code terminal."
        ) from exc


@app.get("/api/status")
def status():
    return get_model_status()


@app.post("/api/retrain")
def retrain():
    try:
        result = train_and_save_model(force=True)
        return {"message": "The local model has been retrained.", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
