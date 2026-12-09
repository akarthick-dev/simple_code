from datetime import datetime
import random
import re
from typing import Any

from upstash_vector import Vector

from app.ai.rag import embed_texts, get_vector_index, is_rag_configured


def _normalize_pin(raw_pin: str) -> str:
    """Keep only digits from spoken PIN codes."""
    return re.sub(r"\D", "", str(raw_pin or ""))


def list_booked_tickets(limit: int = 20) -> list[dict[str, Any]]:
    """Fetch booked loan tickets stored in Upstash Vector."""
    if not is_rag_configured():
        return []
    res = get_vector_index().range(
        prefix="ticket-",
        limit=limit,
        include_metadata=True,
    )
    tickets = [
        dict(v.metadata)
        for v in getattr(res, "vectors", [])
        if getattr(v, "metadata", None)
    ]
    tickets.sort(key=lambda t: t.get("created_at", ""), reverse=True)
    return tickets


class NBFCSessionState:
    """Tracks customer lookup, PIN verification, and ticket booking via Upstash RAG."""

    def __init__(self) -> None:
        self.pending_customer: dict[str, Any] | None = None
        self.verified_customer: dict[str, Any] | None = None
        self.pin_attempts: int = 0
        self.max_attempts: int = 3

    def lookup_customer(self, name: str) -> dict[str, Any]:
        """Search Upstash Vector RAG by customer name without revealing private details."""
        clean_name = (name or "").strip()
        if not clean_name:
            return {"found": False, "message": "Please tell me your name."}

        self.pending_customer = None
        self.verified_customer = None
        self.pin_attempts = 0

        query_vec = embed_texts([f"Customer {clean_name}"], task_type="RETRIEVAL_QUERY")[0]
        matches = get_vector_index().query(vector=query_vec, top_k=8, include_metadata=True)

        lower_q = clean_name.lower()
        chosen: dict[str, Any] | None = None

        for match in matches:
            meta = getattr(match, "metadata", None) or {}
            if meta.get("doc_type") == "ticket":
                continue

            text = str(meta.get("text", ""))
            meta_name = str(meta.get("name", ""))
            score = float(getattr(match, "score", 0.0))

            name_hit = (
                (meta_name and (lower_q in meta_name.lower() or meta_name.lower() in lower_q))
                or (lower_q in text.lower())
            )
            if name_hit:
                chosen = dict(meta)
                if not chosen.get("name"):
                    chosen["name"] = clean_name.title()
                break
            if meta.get("doc_type") == "customer" and score >= 0.72 and chosen is None:
                chosen = dict(meta)

        if not chosen:
            return {
                "found": False,
                "searched_name": clean_name,
                "message": "Customer not found in Upstash Vector records.",
            }

        # Extract 6-digit PIN from uploaded PDF chunk text if not stored separately in metadata
        if not chosen.get("pin_code"):
            pins = re.findall(r"\b\d{6}\b", str(chosen.get("text", "")))
            if pins:
                chosen["pin_code"] = pins[0]

        self.pending_customer = chosen
        return {
            "found": True,
            "customer_name": chosen.get("name", clean_name),
            "next_step": "Ask the customer for their 6-digit PIN code before revealing any details.",
        }

    def verify_pin(self, pin_code: str) -> dict[str, Any]:
        """Verify spoken 6-digit PIN before returning customer/PDF details."""
        if not self.pending_customer:
            return {"verified": False, "message": "Ask for the customer's name first."}

        entered = _normalize_pin(pin_code)
        expected = _normalize_pin(self.pending_customer.get("pin_code", ""))

        if expected and entered != expected:
            self.pin_attempts += 1
            attempts_left = max(0, self.max_attempts - self.pin_attempts)
            return {
                "verified": False,
                "attempts_left": attempts_left,
                "message": (
                    "PIN did not match. Ask them to try again."
                    if attempts_left > 0
                    else "Too many wrong PIN attempts. Politely decline."
                ),
            }

        self.verified_customer = self.pending_customer
        c = self.verified_customer
        return {
            "verified": True,
            "customer_id": c.get("customer_id", "RAG-CUST"),
            "name": c.get("name", "Customer"),
            "city": c.get("city", ""),
            "phone": c.get("phone", ""),
            "loan_type": c.get("loan_type", "Loan"),
            "pre_approved_limit_inr": c.get("pre_approved_limit", 0),
            "interest_rate": c.get("interest_rate", ""),
            "max_tenure": c.get("max_tenure", ""),
            "status": c.get("status", ""),
            "rag_excerpt": c.get("text", ""),
        }

    def book_ticket(
        self,
        loan_type: str = "",
        requested_amount: int | float = 0,
        notes: str = "",
    ) -> dict[str, Any]:
        """Book a loan ticket and persist it directly in Upstash Vector."""
        if not self.verified_customer:
            return {
                "booked": False,
                "message": "Customer must verify their 6-digit PIN code first.",
            }

        c = self.verified_customer
        chosen_loan = (loan_type or "").strip() or c.get("loan_type", "Loan")
        amount = int(requested_amount) if requested_amount else int(c.get("pre_approved_limit", 0) or 0)
        application_number = f"APP-2026-{random.randint(1000, 9999)}"

        ticket = {
            "application_number": application_number,
            "ticket_id": application_number,
            "customer_id": c.get("customer_id", "RAG-CUST"),
            "customer_name": c.get("name", "Customer"),
            "city": c.get("city", "Branch Desk"),
            "phone": c.get("phone", ""),
            "loan_type": chosen_loan,
            "requested_amount": amount,
            "interest_rate": c.get("interest_rate", "As per policy"),
            "status": "Booked · Callback Scheduled",
            "notes": notes.strip(),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        summary = (
            f"Loan Application {application_number} for {ticket['customer_name']}: "
            f"{chosen_loan} for Rs {amount} ({ticket['status']})."
        )
        vec = embed_texts([summary], task_type="RETRIEVAL_DOCUMENT")[0]
        get_vector_index().upsert(
            vectors=[
                Vector(
                    id=f"ticket-{application_number}",
                    vector=vec,
                    metadata={
                        **ticket,
                        "doc_type": "ticket",
                        "title": application_number,
                        "text": summary,
                    },
                )
            ]
        )
        return {"booked": True, "application_number": application_number, "ticket": ticket}
