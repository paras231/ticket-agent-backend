"""LangGraph workflow that turns raw ticket text into a structured triage
result plus a drafted reply.

Two nodes run in sequence:
  1. analyze  - classifies urgency / category / sentiment and summarizes the
                ticket, using a JSON schema so Ollama returns structured
                output directly.
  2. draft    - writes a customer-facing reply informed by the analysis.
"""

import json
import re
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from .llm import chat

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "urgency": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "category": {"type": "string"},
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "summary": {"type": "string"},
    },
    "required": ["urgency", "category", "sentiment", "summary"],
}

ANALYZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a support ticket triage assistant. Read the ticket and "
            "classify it. Urgency must reflect business impact and time "
            "sensitivity. Category should be a short label (e.g. Billing, "
            "Bug Report, Feature Request, Account Access, General Inquiry). "
            "Sentiment reflects the customer's tone. Also write a one "
            "sentence summary of the issue. Respond with raw JSON only - no "
            "markdown formatting, no code fences, no commentary.",
        ),
        ("human", "{ticket}"),
    ]
)

DRAFT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a customer support agent. Write a courteous, helpful "
            "draft reply to the customer, informed by the ticket's urgency, "
            "category, and sentiment. Keep it concise (3-6 sentences), "
            "professional, and acknowledge the customer's concern directly. "
            "Do not invent facts you were not given.",
        ),
        (
            "human",
            "Ticket: {ticket}\n\n"
            "Urgency: {urgency}\nCategory: {category}\nSentiment: {sentiment}\n"
            "Summary: {summary}\n\nWrite the reply.",
        ),
    ]
)


class TicketState(TypedDict):
    ticket: str
    urgency: str
    category: str
    sentiment: str
    summary: str
    draft_response: str


_ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


def _to_ollama_messages(messages) -> list[dict]:
    return [{"role": _ROLE_MAP[m.type], "content": m.content} for m in messages]


_REQUIRED_FIELDS = ("urgency", "category", "sentiment", "summary")

# Matches lines like "**Urgency:** High" or "Category: Billing", which some
# models fall back to instead of raw JSON despite the format schema.
_FIELD_LINE = re.compile(
    r"(?im)^\**\s*(" + "|".join(_REQUIRED_FIELDS) + r")\s*\**\s*:\s*\**\s*(.+?)\s*\**\s*$"
)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def _parse_markdown_fields(text: str) -> dict:
    data = {m.group(1).lower(): m.group(2).strip() for m in _FIELD_LINE.finditer(text)}
    missing = [f for f in _REQUIRED_FIELDS if f not in data]
    if missing:
        raise ValueError(f"Could not find fields {missing} in model output: {text!r}")
    return data


def _parse_analysis(text: str) -> dict:
    """Parse the analysis response as JSON, falling back to markdown-style
    "Key: value" lines for models that ignore the JSON format schema."""
    try:
        return json.loads(_strip_code_fence(text))
    except json.JSONDecodeError:
        return _parse_markdown_fields(text)


def analyze_node(state: TicketState) -> dict:
    messages = ANALYZE_PROMPT.format_messages(ticket=state["ticket"])
    content = chat(_to_ollama_messages(messages), format=ANALYSIS_SCHEMA)
    data = _parse_analysis(content)
    return {
        "urgency": data["urgency"],
        "category": data["category"],
        "sentiment": data["sentiment"],
        "summary": data["summary"],
    }


def draft_node(state: TicketState) -> dict:
    messages = DRAFT_PROMPT.format_messages(
        ticket=state["ticket"],
        urgency=state["urgency"],
        category=state["category"],
        sentiment=state["sentiment"],
        summary=state["summary"],
    )
    content = chat(_to_ollama_messages(messages))
    return {"draft_response": content}


def build_graph():
    graph = StateGraph(TicketState)
    graph.add_node("analyze", analyze_node)
    graph.add_node("draft", draft_node)
    graph.set_entry_point("analyze")
    graph.add_edge("analyze", "draft")
    graph.add_edge("draft", END)
    return graph.compile()


_compiled_graph = build_graph()


def process_ticket(ticket: str) -> dict:
    return _compiled_graph.invoke({"ticket": ticket})
