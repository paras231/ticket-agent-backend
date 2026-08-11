import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .graph import process_ticket
from .models import TicketRequest, TicketResponse

app = FastAPI(title="Ticket Handler AI Agent", version="1.0.0")

_allowed_origins = os.getenv("ALLOWED_ORIGINS", "*")
allow_origins = ["*"] if _allowed_origins == "*" else [o.strip() for o in _allowed_origins.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/tickets/analyze", response_model=TicketResponse)
def analyze_ticket(payload: TicketRequest) -> TicketResponse:
    ticket = payload.ticket.strip()
    if not ticket:
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty")

    try:
        result = process_ticket(ticket)
    except Exception as exc:  # noqa: BLE001
        print(exc)
        raise HTTPException(status_code=502, detail=f"Agent failed: {exc}") from exc

    return TicketResponse(**result)
