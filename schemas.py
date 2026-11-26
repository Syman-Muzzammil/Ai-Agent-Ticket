from typing import Literal
from pydantic import BaseModel, Field, field_validator
from config import CATEGORIES

Category = Literal[
    "billing_payments", "order_tracking", "returns_refunds",
    "account_access", "product_inquiries", "damaged_defective",
    "order_modification", "website_app_bugs", "loyalty_rewards",
    "policy_general"
]

class ClassifyRequest(BaseModel):
    ticket: str = Field(min_length=1, max_length=3000)
    prompt_version: Literal["v1", "v2"] = "v2"
    mode: Literal["local", "live"] | None = None

    @field_validator("ticket")
    @classmethod
    def ticket_not_blank(cls, value):
        if not value.strip():
            raise ValueError("Ticket cannot be blank.")
        return value.strip()

class TicketResult(BaseModel):
    category: Category
    summary: str = Field(min_length=1, max_length=300)
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1, max_length=300)
    model_used: str

class HealthResponse(BaseModel):
    status: str
    categories: int
