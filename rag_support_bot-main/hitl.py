"""
hitl.py - Human-in-the-Loop escalation module

Handles:
- Escalation criteria evaluation
- Queue persistence (JSON file-based)
- Human response injection
"""
import json
import uuid
import os
from datetime import datetime
from typing import Optional

from config import config


# ── Escalation Criteria ───────────────────────────────────────────────────────

ESCALATION_KEYWORDS = [
    "legal", "lawsuit", "sue", "refund", "fraud", "scam",
    "urgent", "emergency", "critical", "hate", "discrimination",
    "billing error", "data breach", "account compromised",
]

COMPLEX_INTENT_KEYWORDS = [
    "how to configure", "integrate", "api", "sdk", "developer",
    "enterprise", "custom", "bulk", "advanced settings",
]


def should_escalate(
    query: str,
    confidence: float,
    intent: str,
    answer: str,
) -> tuple[bool, str]:
    """
    Determine whether a query should be escalated to a human agent.

    Returns (should_escalate: bool, reason: str)

    Escalation triggers:
    1. Confidence below threshold  → not enough context found
    2. Escalation keyword detected → sensitive / high-risk topic
    3. Intent is 'escalate'        → user explicitly requested human
    4. Complex technical query     → needs specialist
    5. LLM returned generic answer → no real answer found
    """
    query_lower = query.lower()

    # 1. Low confidence
    if confidence < config.CONFIDENCE_THRESHOLD:
        return True, f"Low retrieval confidence ({confidence:.2f} < {config.CONFIDENCE_THRESHOLD})"

    # 2. Keyword detection
    for kw in ESCALATION_KEYWORDS:
        if kw in query_lower:
            return True, f"Sensitive keyword detected: '{kw}'"

    # 3. Explicit escalation intent
    if intent == "escalate":
        return True, "User explicitly requested human agent"

    # 4. Complex technical query
    complex_hits = [kw for kw in COMPLEX_INTENT_KEYWORDS if kw in query_lower]
    if len(complex_hits) >= 2:
        return True, f"Complex technical query: {complex_hits}"

    # 5. Generic / no-answer response
    generic_phrases = [
        "i don't know", "i'm not sure", "i cannot find",
        "no information", "not available", "unable to answer",
    ]
    answer_lower = answer.lower()
    for phrase in generic_phrases:
        if phrase in answer_lower:
            return True, f"LLM returned a non-answer: '{phrase}'"

    return False, ""


# ── Queue Management ──────────────────────────────────────────────────────────

def _load_queue() -> list:
    if not os.path.exists(config.HITL_QUEUE_FILE):
        return []
    with open(config.HITL_QUEUE_FILE, "r") as f:
        return json.load(f)


def _save_queue(queue: list) -> None:
    with open(config.HITL_QUEUE_FILE, "w") as f:
        json.dump(queue, f, indent=2)


def enqueue_escalation(
    query: str,
    bot_answer: str,
    confidence: float,
    reason: str,
    session_id: str,
) -> str:
    """
    Add a query to the HITL escalation queue.
    Returns the ticket ID.
    """
    ticket_id = str(uuid.uuid4())[:8].upper()
    ticket = {
        "ticket_id": ticket_id,
        "session_id": session_id,
        "timestamp": datetime.utcnow().isoformat(),
        "status": "pending",
        "query": query,
        "bot_answer": bot_answer,
        "confidence": confidence,
        "escalation_reason": reason,
        "human_response": None,
        "resolved_at": None,
    }
    queue = _load_queue()
    queue.append(ticket)
    _save_queue(queue)
    return ticket_id


def resolve_ticket(ticket_id: str, human_response: str) -> bool:
    """
    Human agent resolves a ticket by providing an answer.
    Returns True on success, False if ticket not found.
    """
    queue = _load_queue()
    for ticket in queue:
        if ticket["ticket_id"] == ticket_id:
            ticket["status"] = "resolved"
            ticket["human_response"] = human_response
            ticket["resolved_at"] = datetime.utcnow().isoformat()
            _save_queue(queue)
            return True
    return False


def get_ticket(ticket_id: str) -> Optional[dict]:
    """Return a ticket by ID, or None if not found."""
    queue = _load_queue()
    for ticket in queue:
        if ticket["ticket_id"] == ticket_id:
            return ticket
    return None


def list_pending_tickets() -> list:
    """Return all unresolved tickets."""
    return [t for t in _load_queue() if t["status"] == "pending"]


def list_all_tickets() -> list:
    return _load_queue()
