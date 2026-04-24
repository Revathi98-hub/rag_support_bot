"""
graph.py - LangGraph workflow engine

Graph structure:
  [START]
     │
     ▼
  classify_intent
     │
     ├──► greeting     ──► respond_greeting  ──► [END]
     │
     ├──► faq / product / policy / general
     │         │
     │         ▼
     │    retrieve_context
     │         │
     │         ▼
     │    generate_answer
     │         │
     │         ├── high confidence ──► format_response ──► [END]
     │         │
     │         └── low confidence / sensitive ──► escalate_to_human ──► [END]
     │
     └──► escalate ──► escalate_to_human ──► [END]
"""
import os
import uuid
from typing import Any, List, Tuple, TypedDict, Optional

# Conditional imports based on provider
if os.getenv("LLM_PROVIDER", "").lower() != "mock":
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.language_models.base import BaseLanguageModel
    from langchain_openai import ChatOpenAI
    from langgraph.graph import StateGraph, START, END
else:
    # Mock mode - define minimal classes
    class Document:
        def __init__(self, page_content, metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

    class HumanMessage:
        def __init__(self, content):
            self.content = content

    class SystemMessage:
        def __init__(self, content):
            self.content = content

    class BaseLanguageModel:
        pass

    # Mock langgraph classes
    class StateGraph:
        def __init__(self, state_class):
            self.state_class = state_class
            self.nodes = {}
            self.edges = []

        def add_node(self, name, func):
            self.nodes[name] = func

        def add_edge(self, start, end):
            self.edges.append((start, end))

        def add_conditional_edges(self, start, func, mapping):
            self.edges.append((start, func, mapping))

        def compile(self):
            return MockCompiledGraph(self)

    class MockDocument:
        """Mock document class for demo purposes."""
        def __init__(self, content: str, metadata: dict = None):
            self.page_content = content
            self.metadata = metadata or {}

    class MockCompiledGraph:
        def __init__(self, graph):
            self.graph = graph

        def invoke(self, state):
            # Simulate the full RAG workflow with mock components
            query = state["query"]

            # Mock intent classification
            intent = "general"
            if any(word in query.lower() for word in ["hello", "hi", "hey"]):
                intent = "greeting"
            elif any(word in query.lower() for word in ["return", "refund", "policy", "shipping"]):
                intent = "policy"

            # Mock retrieval
            mock_docs = [
                MockDocument("Our return policy allows you to return items within 30 days of purchase.", {"source": "policies.pdf", "page": 1}),
                MockDocument("We offer free standard shipping on orders over $50.", {"source": "shipping.pdf", "page": 2}),
            ]
            retrieved_docs = [(doc, 0.85) for doc in mock_docs]

            # Mock context building
            context = "\n\n".join([doc.page_content for doc, _ in retrieved_docs])

            # Mock answer generation based on query
            if "return" in query.lower():
                raw_answer = "Our return policy allows you to return items within 30 days of purchase. Items must be in original condition with tags attached. Please contact our support team to initiate a return."
            elif "shipping" in query.lower():
                raw_answer = "We offer free standard shipping on orders over $50. Standard shipping takes 3-5 business days, while express shipping is available for an additional fee."
            elif "warranty" in query.lower():
                raw_answer = "All our products come with a 1-year warranty covering manufacturing defects. Extended warranty options are available for purchase."
            else:
                raw_answer = "Thank you for your question. Based on our knowledge base, I can help you with information about our products, policies, and services."

            return {
                **state,
                "intent": intent,
                "retrieved_docs": retrieved_docs,
                "context": context,
                "confidence": 0.8,
                "raw_answer": raw_answer,
                "final_answer": raw_answer,
                "route": "answer",
                "escalation_reason": "",
                "escalated": False,
            }

    START = "START"
    END = "END"

from config import config
from retrieval import retrieve_documents, build_context, compute_confidence
from hitl import should_escalate, enqueue_escalation


# ── Custom GROQ LLM Class ─────────────────────────────────────────────────────

if os.getenv("LLM_PROVIDER", "").lower() != "mock":
    class GroqLLM(BaseLanguageModel):
        """Custom GROQ LLM implementation compatible with LangChain."""

        def __init__(self, api_key: str, model: str = "mixtral-8x7b-32768", temperature: float = 0.2, max_tokens: int = 1024):
            super().__init__()
            try:
                import groq
                self.client = groq.Groq(api_key=api_key)
            except ImportError:
                raise ImportError("groq package is required. Install it with: pip install groq")
            self.model = model
            self.temperature = temperature
            self.max_tokens = max_tokens

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            """Generate response from GROQ."""
            # Convert messages to GROQ format
            groq_messages = []
            for msg in messages:
                if isinstance(msg, SystemMessage):
                    groq_messages.append({"role": "system", "content": msg.content})
                elif isinstance(msg, HumanMessage):
                    groq_messages.append({"role": "user", "content": msg.content})
                else:
                    groq_messages.append({"role": "user", "content": str(msg.content)})

            response = self.client.chat.completions.create(
                model=self.model,
                messages=groq_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop=stop
            )

            from langchain_core.outputs import Generation, LLMResult
            return LLMResult(
                generations=[Generation(text=response.choices[0].message.content)]
            )

        @property
        def _llm_type(self) -> str:
            return "groq"


# ── Mock LLM Class (No API Key Required) ──────────────────────────────────────

class MockLLM(BaseLanguageModel):
    """Mock LLM implementation that doesn't require API keys."""

    def __init__(self, model: str = "mock", temperature: float = 0.2, max_tokens: int = 1024):
        super().__init__()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """Generate mock response based on the system prompt."""
        from langchain_core.outputs import Generation, LLMResult

        # Get the system message to determine what kind of response to generate
        system_content = ""
        user_content = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_content = msg.content
            elif isinstance(msg, HumanMessage):
                user_content = msg.content

        # Intent classification
        if "intent classifier" in system_content.lower():
            # Simple keyword-based intent classification
            query_lower = user_content.lower()
            if any(word in query_lower for word in ["hello", "hi", "hey", "good morning", "good afternoon"]):
                response_text = "greeting"
            elif any(word in query_lower for word in ["return", "refund", "policy", "shipping", "warranty"]):
                response_text = "policy"
            elif any(word in query_lower for word in ["how to", "how do", "feature", "product"]):
                response_text = "product"
            elif any(word in query_lower for word in ["human", "agent", "person", "speak to"]):
                response_text = "escalate"
            else:
                response_text = "general"

        # RAG answer generation
        elif "customer support assistant" in system_content.lower():
            # Simple mock responses based on common questions
            query_lower = user_content.lower()
            if "return" in query_lower or "refund" in query_lower:
                response_text = "Our return policy allows you to return items within 30 days of purchase. Items must be in original condition with tags attached. Please contact our support team to initiate a return."
            elif "shipping" in query_lower or "delivery" in query_lower:
                response_text = "We offer free standard shipping on orders over $50. Standard shipping takes 3-5 business days, while express shipping is available for an additional fee."
            elif "warranty" in query_lower or "guarantee" in query_lower:
                response_text = "All our products come with a 1-year warranty covering manufacturing defects. Extended warranty options are available for purchase."
            elif "payment" in query_lower or "pay" in query_lower:
                response_text = "We accept all major credit cards, PayPal, and Apple Pay. Payment is processed securely at checkout."
            elif "size" in query_lower or "fit" in query_lower:
                response_text = "Please refer to our size guide on the product page. If you're between sizes, we recommend sizing up for a more comfortable fit."
            else:
                response_text = "Thank you for your question. Based on our knowledge base, I can help you with information about our products, policies, and services. Could you please provide more details about what you're looking for?"

        else:
            response_text = "I'm a mock AI assistant. This is a demonstration response without using any external API."

        return LLMResult(
            generations=[Generation(text=response_text)]
        )

    @property
    def _llm_type(self) -> str:
        return "mock"


# ── Graph State ───────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    """State object passed between all graph nodes."""
    # Input
    query: str
    session_id: str

    # Classification
    intent: str                                    # greeting | faq | product | policy | escalate | general

    # Retrieval
    retrieved_docs: List[Tuple[Document, float]]   # (doc, score) pairs
    context: str                                   # formatted context string
    confidence: float                              # overall retrieval confidence

    # Generation
    raw_answer: str                                # LLM output
    final_answer: str                              # formatted answer for user

    # Routing
    route: str                                     # "answer" | "escalate"

    # HITL
    escalated: bool
    ticket_id: Optional[str]
    escalation_reason: str


# ── LLM factory ──────────────────────────────────────────────────────────────

def _get_llm() -> Any:
    provider = config.LLM_PROVIDER.lower()

    if provider == "groq" and 'GroqLLM' in globals():
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is required when LLM_PROVIDER=groq. "
                "Set GROQ_API_KEY in your .env file."
            )
        return GroqLLM(
            api_key=config.GROQ_API_KEY,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    elif provider == "openai" and 'ChatOpenAI' in globals():
        if not config.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai. "
                "Set OPENAI_API_KEY in your .env file."
            )
        return ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            api_key=config.OPENAI_API_KEY,
        )

    # Default to mock LLM if no API keys are provided or mock provider
    elif provider == "mock" or (not config.OPENAI_API_KEY and not config.GROQ_API_KEY):
        return MockLLM(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider}. "
            "Supported providers: openai, groq, mock"
        )


# ── Node: classify_intent ─────────────────────────────────────────────────────

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a customer support system.
Classify the user query into exactly one of these categories:
- greeting      : hello, hi, how are you, thanks
- faq           : frequently asked question about a product or service
- product       : question about a specific product feature or how to use it
- policy        : question about return policy, shipping, refunds, terms
- escalate      : user explicitly wants to talk to a human agent
- general       : any other support query

Reply with ONLY the category name, nothing else."""


def classify_intent(state: GraphState) -> GraphState:
    """Node: classify user intent using LLM."""
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=state["query"]),
    ])
    intent = response.content.strip().lower()

    # Sanitize in case LLM adds extra text
    valid_intents = {"greeting", "faq", "product", "policy", "escalate", "general"}
    if intent not in valid_intents:
        intent = "general"

    return {**state, "intent": intent}


# ── Node: retrieve_context ────────────────────────────────────────────────────

def retrieve_context(state: GraphState) -> GraphState:
    """Node: semantic retrieval from ChromaDB."""
    docs_with_scores = retrieve_documents(state["query"])
    context = build_context(docs_with_scores)
    confidence = compute_confidence(docs_with_scores)

    return {
        **state,
        "retrieved_docs": docs_with_scores,
        "context": context,
        "confidence": confidence,
    }


# ── Node: generate_answer ─────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a helpful, professional customer support assistant.
Use ONLY the provided context to answer the user's question.
If the context does not contain enough information, say clearly that you don't have that information.
Be concise, friendly, and accurate. Do not make up information.

Context:
{context}"""


def generate_answer(state: GraphState) -> GraphState:
    """Node: generate answer using LLM + retrieved context."""
    if not state["context"]:
        raw_answer = (
            "I'm sorry, I couldn't find relevant information in our knowledge base "
            "to answer your question."
        )
    else:
        llm = _get_llm()
        system = RAG_SYSTEM_PROMPT.format(context=state["context"])
        response = llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=state["query"]),
        ])
        raw_answer = response.content.strip()

    # Determine routing
    escalate_flag, reason = should_escalate(
        query=state["query"],
        confidence=state["confidence"],
        intent=state["intent"],
        answer=raw_answer,
    )
    route = "escalate" if escalate_flag else "answer"

    return {
        **state,
        "raw_answer": raw_answer,
        "route": route,
        "escalation_reason": reason,
    }


# ── Node: respond_greeting ────────────────────────────────────────────────────

def respond_greeting(state: GraphState) -> GraphState:
    """Node: handle greetings without retrieval."""
    greetings = {
        "hello": "Hello! 👋 Welcome to customer support. How can I help you today?",
        "hi": "Hi there! 😊 How can I assist you?",
        "thanks": "You're welcome! Is there anything else I can help you with?",
        "thank you": "Happy to help! Let me know if you need anything else.",
    }
    query_lower = state["query"].lower()
    for trigger, reply in greetings.items():
        if trigger in query_lower:
            return {**state, "final_answer": reply, "escalated": False, "ticket_id": None}

    return {
        **state,
        "final_answer": "Hello! I'm your customer support assistant. How can I help you today?",
        "escalated": False,
        "ticket_id": None,
    }


# ── Node: format_response ─────────────────────────────────────────────────────

def format_response(state: GraphState) -> GraphState:
    """Node: finalize and format the answer for the user."""
    answer = state["raw_answer"]
    confidence = state["confidence"]

    # Add source hint if low-ish confidence but still answered
    if confidence < 0.65:
        answer += (
            "\n\n_Note: This answer is based on the closest matching information "
            "in our knowledge base. If this doesn't fully address your concern, "
            "please ask a more specific question._"
        )

    return {**state, "final_answer": answer, "escalated": False, "ticket_id": None}


# ── Node: escalate_to_human ───────────────────────────────────────────────────

def escalate_to_human(state: GraphState) -> GraphState:
    """Node: escalate to human agent and create HITL ticket."""
    ticket_id = enqueue_escalation(
        query=state["query"],
        bot_answer=state.get("raw_answer", ""),
        confidence=state.get("confidence", 0.0),
        reason=state.get("escalation_reason", "Manual escalation"),
        session_id=state["session_id"],
    )

    final_answer = (
        f"🎫 Your query has been escalated to a human agent.\n\n"
        f"**Ticket ID:** `{ticket_id}`\n\n"
        f"Our team will review your question and respond shortly. "
        f"You can check ticket status using the ticket ID above.\n\n"
        f"_Reason: {state.get('escalation_reason', 'Escalated for human review')}_"
    )

    return {
        **state,
        "final_answer": final_answer,
        "escalated": True,
        "ticket_id": ticket_id,
    }


# ── Conditional Edges ─────────────────────────────────────────────────────────

def route_by_intent(state: GraphState) -> str:
    """Route after intent classification."""
    if state["intent"] == "greeting":
        return "greeting"
    elif state["intent"] == "escalate":
        return "escalate"
    else:
        return "retrieve"


def route_by_confidence(state: GraphState) -> str:
    """Route after answer generation based on confidence / escalation flag."""
    return state.get("route", "answer")


# ── Build Graph ───────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph workflow."""
    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("retrieve_context", retrieve_context)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("respond_greeting", respond_greeting)
    builder.add_node("format_response", format_response)
    builder.add_node("escalate_to_human", escalate_to_human)

    # Entry edge
    builder.add_edge(START, "classify_intent")

    # Conditional routing after intent classification
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "greeting": "respond_greeting",
            "escalate": "escalate_to_human",
            "retrieve": "retrieve_context",
        },
    )

    # Fixed edges in the RAG pipeline
    builder.add_edge("retrieve_context", "generate_answer")

    # Conditional routing after answer generation
    builder.add_conditional_edges(
        "generate_answer",
        route_by_confidence,
        {
            "answer": "format_response",
            "escalate": "escalate_to_human",
        },
    )

    # Terminal edges
    builder.add_edge("respond_greeting", END)
    builder.add_edge("format_response", END)
    builder.add_edge("escalate_to_human", END)

    return builder.compile()


# ── Public API ────────────────────────────────────────────────────────────────

# Compiled graph (singleton)
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_query(query: str, session_id: str = None) -> dict:
    """
    Run a user query through the complete RAG graph.

    Returns a result dict with:
        - answer: str
        - intent: str
        - confidence: float
        - escalated: bool
        - ticket_id: str | None
        - escalation_reason: str
    """
    if not session_id:
        session_id = str(uuid.uuid4())[:8]

    initial_state: GraphState = {
        "query": query,
        "session_id": session_id,
        "intent": "",
        "retrieved_docs": [],
        "context": "",
        "confidence": 0.0,
        "raw_answer": "",
        "final_answer": "",
        "route": "answer",
        "escalated": False,
        "ticket_id": None,
        "escalation_reason": "",
    }

    graph = get_graph()
    final_state = graph.invoke(initial_state)

    return {
        "answer": final_state["final_answer"],
        "intent": final_state["intent"],
        "confidence": final_state["confidence"],
        "escalated": final_state["escalated"],
        "ticket_id": final_state["ticket_id"],
        "escalation_reason": final_state["escalation_reason"],
    }
