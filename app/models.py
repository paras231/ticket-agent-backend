from pydantic import BaseModel, Field


class TicketRequest(BaseModel):
    ticket: str = Field(..., min_length=1, description="Raw ticket text submitted by the user")


class TicketResponse(BaseModel):
    urgency: str
    category: str
    sentiment: str
    summary: str
    draft_response: str
