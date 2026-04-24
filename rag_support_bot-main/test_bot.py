"""
test_bot.py - Test suite for the RAG Support Bot
Run: python test_bot.py
"""
import os
import sys
import json
from unittest.mock import patch, MagicMock

# ── Mock OpenAI before importing graph ────────────────────────────────────────
# This allows tests to run without a real API key

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

from config import config
from hitl import (
    should_escalate,
    enqueue_escalation,
    resolve_ticket,
    get_ticket,
    list_pending_tickets,
)
from retrieval import compute_confidence, build_context


def run_test(name: str, fn):
    try:
        fn()
        print(f"  ✅ {name}")
        return True
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        return False


# ── HITL Tests ────────────────────────────────────────────────────────────────

def test_escalate_low_confidence():
    escalate, reason = should_escalate(
        query="What is the weather?",
        confidence=0.2,
        intent="general",
        answer="Here is some information.",
    )
    assert escalate, "Should escalate on low confidence"
    assert "confidence" in reason.lower()


def test_no_escalate_high_confidence():
    escalate, reason = should_escalate(
        query="What is your return policy?",
        confidence=0.85,
        intent="policy",
        answer="Our return policy is 30 days with receipt.",
    )
    assert not escalate, "Should NOT escalate on high confidence"


def test_escalate_keyword():
    escalate, reason = should_escalate(
        query="I want to sue your company",
        confidence=0.9,
        intent="general",
        answer="We understand your concern.",
    )
    assert escalate, "Should escalate on sensitive keyword"
    assert "lawsuit" in reason.lower() or "sue" in reason.lower()


def test_escalate_explicit_intent():
    escalate, reason = should_escalate(
        query="Let me talk to a human",
        confidence=0.9,
        intent="escalate",
        answer="Sure.",
    )
    assert escalate
    assert "explicit" in reason.lower()


def test_escalate_no_answer():
    escalate, reason = should_escalate(
        query="Tell me the secret",
        confidence=0.9,
        intent="general",
        answer="I don't know the answer to this.",
    )
    assert escalate


def test_ticket_lifecycle(tmp_path):
    # Override queue file to temp
    original = config.HITL_QUEUE_FILE
    config.HITL_QUEUE_FILE = str(tmp_path / "test_queue.json")

    ticket_id = enqueue_escalation(
        query="Test query",
        bot_answer="Test answer",
        confidence=0.3,
        reason="Low confidence",
        session_id="test-session",
    )
    assert len(ticket_id) == 8

    ticket = get_ticket(ticket_id)
    assert ticket is not None
    assert ticket["status"] == "pending"

    pending = list_pending_tickets()
    assert any(t["ticket_id"] == ticket_id for t in pending)

    success = resolve_ticket(ticket_id, "Here is the human answer.")
    assert success

    resolved = get_ticket(ticket_id)
    assert resolved["status"] == "resolved"
    assert resolved["human_response"] == "Here is the human answer."

    config.HITL_QUEUE_FILE = original


# ── Retrieval Tests ───────────────────────────────────────────────────────────

def test_confidence_empty():
    score = compute_confidence([])
    assert score == 0.0


def test_confidence_single():
    mock_doc = MagicMock()
    score = compute_confidence([(mock_doc, 0.8)])
    assert score == 0.8


def test_confidence_multiple():
    mock_doc = MagicMock()
    score = compute_confidence([(mock_doc, 0.9), (mock_doc, 0.6), (mock_doc, 0.4)])
    assert 0.4 < score < 0.9, f"Expected weighted average, got {score}"


def test_build_context_empty():
    ctx = build_context([])
    assert ctx == ""


def test_build_context():
    mock_doc = MagicMock()
    mock_doc.page_content = "This is test content."
    mock_doc.metadata = {"source": "test.pdf", "page": 1}
    ctx = build_context([(mock_doc, 0.85)])
    assert "test.pdf" in ctx
    assert "This is test content." in ctx
    assert "0.85" in ctx


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import tempfile, pathlib

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  RAG Support Bot - Test Suite")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    tmp = pathlib.Path(tempfile.mkdtemp())

    tests = [
        ("HITL: Low confidence escalation",    test_escalate_low_confidence),
        ("HITL: High confidence no escalation", test_no_escalate_high_confidence),
        ("HITL: Keyword detection",             test_escalate_keyword),
        ("HITL: Explicit escalate intent",      test_escalate_explicit_intent),
        ("HITL: No-answer detection",           test_escalate_no_answer),
        ("HITL: Full ticket lifecycle",         lambda: test_ticket_lifecycle(tmp)),
        ("Retrieval: Empty confidence",         test_confidence_empty),
        ("Retrieval: Single doc confidence",    test_confidence_single),
        ("Retrieval: Multi-doc confidence",     test_confidence_multiple),
        ("Retrieval: Empty context",            test_build_context_empty),
        ("Retrieval: Context building",         test_build_context),
    ]

    passed = sum(run_test(name, fn) for name, fn in tests)
    total = len(tests)

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  Results: {passed}/{total} passed")
    if passed == total:
        print("  🎉 All tests passed!")
    else:
        print(f"  ⚠️  {total - passed} test(s) failed")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
