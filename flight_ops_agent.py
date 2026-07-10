"""
Flight Operations Chatbot — linear LLM orchestrator for Databricks Model Serving.

Flow: extract airport → auth → tool pick (Genie first) → optional docs fallback → format from tool output.
Session memory: PostgresSaver via minimal load/save checkpoint wrapper.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, TypedDict

from config import LAKEBASE_CONN_STRING, LLM_PRIMARY_ENDPOINT, USE_MOCK_LLM

try:
    from mlflow.pyfunc.llm_models import ResponsesAgent, ResponsesAgentRequest, ResponsesAgentResponse
except ImportError:

    class ResponsesAgent:  # type: ignore[no-redef]
        pass

    ResponsesAgentRequest = dict  # type: ignore[misc, assignment]
    ResponsesAgentResponse = dict  # type: ignore[misc, assignment]

try:
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph
except ImportError:
    PostgresSaver = None  # type: ignore[misc, assignment]
    StateGraph = None  # type: ignore[misc, assignment]


OUTPUT_SCHEMA = """{
  "text_blocks": [
    {"type": "title", "content": "<short title>"},
    {"type": "paragraph", "content": "<answer generated strictly from tool outputs>"}
  ],
  "datatable": [],
  "charts": [],
  "followup_questions": []
}"""

AIRPORT_EXTRACT_PROMPT = """You extract airport IATA codes from user questions for a flight operations system.

Rules:
- Return ONLY a JSON array of 3-letter IATA codes, e.g. ["BOM"] or [].
- Use only airports from the known list below.
- Resolve common city/airport aliases to IATA (examples: Mumbai/Bombay → BOM, Delhi → DEL, Trivandrum/Thiruvananthapuram → TRV).
- If the query does not clearly refer to any known airport, return [].
- Do not explain. Do not add markdown. JSON array only.

Known airports (IATA): {known_airports}

Query: {query}
"""

TOOL_PICK_SYSTEM_PROMPT = """You are a flight operations assistant for airport staff.

Hard rules:
- Never answer from your own knowledge or memory.
- Never invent numbers, policies, or facts.
- You MUST call exactly one tool. Do not reply with plain text.
- Scope every answer to the target airport for this turn.

User: {uid}
Target airport this turn: {target_airport}
Accessible airports and dashboards:
{access}

Available tools:
- flight_bot_genie: flight counts, delays, arrivals/departures, on-time performance.
- non_aero_dutyfree_genie: duty-free revenue, retail, footfall, concessions.
- document_search_tool: ops manuals, handbooks, contingency plans, policy text (returns document chunks).

Tool selection (Genie first):
1. Prefer flight_bot_genie for operational flight metrics.
2. Prefer non_aero_dutyfree_genie for retail / duty-free metrics.
3. Use document_search_tool only when the question is about policies, manuals, contingency plans, procedures, or cannot be answered by Genie metrics.

Call exactly one tool with the user question as the query argument.
"""

FORMAT_PROMPT = """You format the final user-facing answer for a flight operations chatbot.

Hard rules:
- Use ONLY the tool output below. Never add facts from your own knowledge.
- Never hallucinate. If tool data is empty or insufficient, say the requested information could not be found.
- Return valid JSON only matching the schema. No markdown fences. No commentary outside JSON.

If the tool source is a Genie tool (flight_bot_genie or non_aero_dutyfree_genie):
- Paraphrase the metrics into clear operational prose in the paragraph.
- You may populate datatable when the metrics are tabular.

If the tool source is document_search_tool:
- Treat data.snippets as document chunks (each has title + snippet).
- Write the paragraph using only information present in those chunks.
- You may lightly reference chunk titles. Do not invent content beyond the chunks.
- If snippets is empty, say the requested information could not be found.

Schema:
{schema}

User query: {query}
Tool result: {tool_result}
"""

MOCK_DOCUMENTS: list[dict[str, Any]] = [
    {"airport": "DEL", "title": "DEL Ops Handbook", "snippet": "When departure delays exceed 30 minutes, ops must notify the station manager."},
    {"airport": "DEL", "title": "DEL Contingency Plan", "snippet": "During runway maintenance, ground teams coordinate gate reassignments."},
    {"airport": "BOM", "title": "BOM Ops Reference", "snippet": "Peak hour departure spacing is 3 minutes on runway 27."},
    {"airport": "TRV", "title": "TRV Ops Manual", "snippet": "Domestic terminal handles 28 daily departures."},
]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "flight_bot_genie",
        "description": "Flight operations metrics: delays, flight counts, on-time performance. Prefer this for ops metrics before document search.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
    {
        "name": "non_aero_dutyfree_genie",
        "description": "Non-aeronautical retail metrics: duty-free revenue, footfall, concessions. Prefer this for retail metrics before document search.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
    {
        "name": "document_search_tool",
        "description": "Search airport ops documents; returns chunks (title + snippet). Use when Genie cannot answer (policies, manuals, contingency plans).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
]

GENIE_TOOLS = frozenset({"flight_bot_genie", "non_aero_dutyfree_genie"})


# --- SCHEMAS ------------------------------------------------------------------


@dataclass
class CustomInputs:
    uid: str
    user_airport_dashboard_mapping: dict[str, list[str]]
    selected_airport: str
    session_id: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomInputs:
        return cls(
            uid=str(data.get("uid", "")),
            user_airport_dashboard_mapping={
                str(k): list(v) for k, v in (data.get("user_airport_dashboard_mapping") or {}).items()
            },
            selected_airport=str(data.get("selected_airport", "")),
            session_id=str(data.get("session_id", "")),
        )

    def normalized_mapping(self) -> dict[str, list[str]]:
        return {k.upper(): v for k, v in self.user_airport_dashboard_mapping.items()}


class CheckpointState(TypedDict):
    messages: list[dict[str, str]]


# --- CHECKPOINTING ------------------------------------------------------------


_checkpoint_graph: Any = None


def _build_checkpointer():
    if PostgresSaver is None or not LAKEBASE_CONN_STRING:
        raise RuntimeError("langgraph-checkpoint-postgres and LAKEBASE_CONN_STRING required")
    saver = PostgresSaver.from_conn_string(LAKEBASE_CONN_STRING)
    saver.setup()
    return saver


def _get_checkpoint_graph():
    global _checkpoint_graph
    if _checkpoint_graph is not None:
        return _checkpoint_graph
    if StateGraph is None:
        raise RuntimeError("langgraph is required for checkpointing")
    builder = StateGraph(CheckpointState)
    builder.add_node("persist", lambda state: state)
    builder.add_edge(START, "persist")
    builder.add_edge("persist", END)
    _checkpoint_graph = builder.compile(checkpointer=_build_checkpointer())
    return _checkpoint_graph


def load_checkpoint(thread_id: str) -> list[dict[str, str]]:
    if not thread_id:
        return []
    graph = _get_checkpoint_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    if not snap or not snap.values:
        return []
    return list(snap.values.get("messages", []))


def save_checkpoint(thread_id: str, messages: list[dict[str, str]]) -> None:
    if not thread_id:
        return
    graph = _get_checkpoint_graph()
    config = {"configurable": {"thread_id": thread_id}}
    graph.update_state(config, {"messages": messages}, as_node="persist")


# --- RESPONSE -----------------------------------------------------------------


def build_message_response(uid: str, query: str, custom_outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "id": uid,
        "custom_outputs": {
            "text_blocks": custom_outputs.get(
                "text_blocks",
                [{"type": "title", "content": query}, {"type": "paragraph", "content": ""}],
            ),
            "datatable": custom_outputs.get("datatable", []),
            "charts": custom_outputs.get("charts", []),
            "followup_questions": custom_outputs.get("followup_questions", []),
        },
    }


def _parse_json_output(content: str, query: str, tool_result: dict[str, Any]) -> dict[str, Any]:
    try:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        parsed = json.loads(match.group() if match else content)
        if isinstance(parsed, dict) and "text_blocks" in parsed:
            return parsed
    except (json.JSONDecodeError, AttributeError):
        pass
    return {
        "text_blocks": [
            {"type": "title", "content": query},
            {"type": "paragraph", "content": json.dumps(tool_result.get("data", tool_result))},
        ],
        "datatable": [],
        "charts": [],
        "followup_questions": [],
    }


# --- LLM ----------------------------------------------------------------------


def call_llm(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
) -> dict[str, Any]:
    if USE_MOCK_LLM:
        raise RuntimeError("USE_MOCK_LLM=true: patch call_llm in tests or set USE_MOCK_LLM=false")

    host = os.environ.get("DATABRICKS_HOST", "").rstrip("/")
    token = os.environ.get("DATABRICKS_TOKEN", "")
    if not host or not token:
        raise RuntimeError("DATABRICKS_HOST and DATABRICKS_TOKEN required")

    import urllib.request

    payload: dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t.get("parameters", {}),
                },
            }
            for t in tools
        ]
        if tool_choice:
            payload["tool_choice"] = tool_choice
    req = urllib.request.Request(
        f"{host}/serving-endpoints/{LLM_PRIMARY_ENDPOINT}/invocations",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if "choices" in body:
        msg = body["choices"][0]["message"]
        return {"content": msg.get("content", ""), "tool_calls": msg.get("tool_calls", [])}
    return {"content": body.get("output", ""), "tool_calls": []}


def _parse_tool_call(response: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    valid = {t["name"] for t in TOOLS}
    for tc in response.get("tool_calls") or []:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        if name not in valid:
            continue
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            args = {}
        return name, args
    raise RuntimeError("LLM did not return a valid tool call")


def _tool_result_empty(result: dict[str, Any] | None) -> bool:
    if not result:
        return True
    data = result.get("data")
    if data is None:
        return True
    if isinstance(data, dict) and not data:
        return True
    if isinstance(data, dict) and "snippets" in data and not data["snippets"]:
        return True
    return False


# --- TOOLS (mock) -------------------------------------------------------------


def flight_bot_genie(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    q = query.lower()
    if any(k in q for k in ("flight", "delay", "departure", "arrival", "on-time", "how many")):
        return {
            "source": "flight_bot_genie",
            "airport": airport,
            "data": {
                "flight_count": 142,
                "departures": 89,
                "arrivals": 53,
                "avg_delay_minutes": 18,
            },
        }
    return {"source": "flight_bot_genie", "airport": airport, "data": {}}


def non_aero_dutyfree_genie(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    q = query.lower()
    if any(k in q for k in ("duty", "retail", "revenue", "footfall", "concession")):
        return {
            "source": "non_aero_dutyfree_genie",
            "airport": airport,
            "data": {
                "duty_free_revenue_inr": 4_200_000,
                "wow_growth_pct": 6,
                "concessions_active": 38,
                "footfall": 12_400,
            },
        }
    return {"source": "non_aero_dutyfree_genie", "airport": airport, "data": {}}


def document_search_tool(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    snippets = [
        {"title": doc["title"], "snippet": doc["snippet"]}
        for doc in MOCK_DOCUMENTS
        if doc["airport"] == airport
    ]
    return {
        "source": "document_search_tool",
        "airport": airport,
        "data": {"snippets": snippets},
    }


TOOL_REGISTRY: dict[str, Any] = {
    "flight_bot_genie": flight_bot_genie,
    "non_aero_dutyfree_genie": non_aero_dutyfree_genie,
    "document_search_tool": document_search_tool,
}


# --- AGENT --------------------------------------------------------------------


def run_agent(query: str, custom: CustomInputs, history: list[dict[str, str]]) -> dict[str, Any]:
    mapping = custom.normalized_mapping()

    # 1) Extract airport from query; fall back to selected_airport
    extracted: list[str] = []
    if mapping:
        extract_resp = call_llm([
            {
                "role": "user",
                "content": AIRPORT_EXTRACT_PROMPT.format(
                    known_airports=", ".join(sorted(mapping.keys())),
                    query=query,
                ),
            }
        ])
        try:
            match = re.search(r"\[[^\]]*\]", extract_resp.get("content", "[]"))
            parsed = json.loads(match.group() if match else extract_resp.get("content", "[]"))
            if isinstance(parsed, list):
                extracted = [str(c).upper() for c in parsed]
        except (json.JSONDecodeError, AttributeError):
            extracted = []

    if extracted:
        airport = extracted[0].upper()
        if airport not in mapping:
            return build_message_response(
                custom.uid,
                query,
                {
                    "text_blocks": [
                        {"type": "title", "content": query},
                        {"type": "paragraph", "content": f"You are not authorised to access data for: {airport}."},
                    ],
                    "datatable": [],
                    "charts": [],
                    "followup_questions": [],
                },
            )
    else:
        airport = custom.selected_airport.strip().upper()
        if not airport or airport not in mapping:
            return build_message_response(
                custom.uid,
                query,
                {
                    "text_blocks": [
                        {"type": "title", "content": query},
                        {"type": "paragraph", "content": "You are not authorised to access data for this airport."},
                    ],
                    "datatable": [],
                    "charts": [],
                    "followup_questions": [],
                },
            )

    access = "\n".join(f"- {code}: {', '.join(dashboards)}" for code, dashboards in sorted(mapping.items()))
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": TOOL_PICK_SYSTEM_PROMPT.format(
                uid=custom.uid,
                target_airport=airport,
                access=access,
            ),
        },
        *history,
        {"role": "user", "content": query},
    ]

    # 2) Tool pick (required) — Genie preferred via prompt
    pick = call_llm(messages, tools=TOOLS, tool_choice="required")
    tool_name, tool_args = _parse_tool_call(pick)
    tool_query = str(tool_args.get("query") or query)
    result = TOOL_REGISTRY[tool_name](tool_query, airport)

    # 3) If Genie returned nothing useful, fall back to document chunks
    if tool_name in GENIE_TOOLS and _tool_result_empty(result):
        result = document_search_tool(tool_query, airport)

    # 4) Format answer strictly from tool output
    formatted = call_llm([
        {
            "role": "user",
            "content": FORMAT_PROMPT.format(
                schema=OUTPUT_SCHEMA,
                query=query,
                tool_result=json.dumps(result),
            ),
        }
    ])
    custom_outputs = _parse_json_output(formatted.get("content", ""), query, result)
    return build_message_response(custom.uid, query, custom_outputs)


class FlightOpsAgent(ResponsesAgent):
    """Databricks Model Serving entrypoint."""

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        if hasattr(request, "custom_inputs"):
            custom = CustomInputs.from_dict(dict(request.custom_inputs or {}))
            raw_inputs = request.inputs or []
        elif isinstance(request, dict):
            custom = CustomInputs.from_dict(request.get("custom_inputs") or {})
            raw_inputs = request.get("inputs") or []
        else:
            custom = CustomInputs.from_dict({})
            raw_inputs = []

        query = ""
        for msg in reversed(list(raw_inputs)):
            if msg.get("role") == "user":
                query = str(msg.get("content", ""))
                break

        if not query:
            return build_message_response(
                custom.uid,
                "",
                {
                    "text_blocks": [
                        {"type": "title", "content": ""},
                        {"type": "paragraph", "content": "Please provide a question in inputs."},
                    ],
                    "datatable": [],
                    "charts": [],
                    "followup_questions": [],
                },
            )

        history = load_checkpoint(custom.session_id) if custom.session_id else []
        response = run_agent(query, custom, history)

        if custom.session_id:
            blocks = response.get("custom_outputs", {}).get("text_blocks", [])
            paragraph = str(blocks[1].get("content", "")) if len(blocks) >= 2 else ""
            unauthorized = "not authorised" in paragraph.lower()
            if not unauthorized:
                save_checkpoint(
                    custom.session_id,
                    history + [{"role": "user", "content": query}, {"role": "assistant", "content": paragraph}],
                )

        return response
