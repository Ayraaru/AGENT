"""
Flight Operations Chatbot — Databricks Model Serving agent.

Flow: extract airport → auth → tool pick (Genie first) → optional docs fallback → format from tool output.
Session memory: Lakebase via DatabricksPostgresConnection + PostgresSaver.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, TypedDict

try:
    import mlflow
except ImportError:
    mlflow = None  # type: ignore[assignment]

from config import (
    AIRPORT_EXTRACT_PROMPT,
    DOCUMENT_SEARCH_TOOL,
    FLIGHT_BOT_GENIE,
    FORMAT_PROMPT,
    GENIE_TOOLS,
    LAKEBASE,
    LLM_PRIMARY_ENDPOINT,
    NON_AERO_DUTYFREE_GENIE,
    OUTPUT_SCHEMA,
    TOOL_PICK_SYSTEM_PROMPT,
    TOOLS,
    get_deploy_client,
)

try:
    from mlflow.pyfunc import ResponsesAgent
    from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
except ImportError:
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


MOCK_DOCUMENTS: list[dict[str, Any]] = [
    {"airport": "DEL", "title": "DEL Ops Handbook", "snippet": "When departure delays exceed 30 minutes, ops must notify the station manager."},
    {"airport": "DEL", "title": "DEL Contingency Plan", "snippet": "During runway maintenance, ground teams coordinate gate reassignments."},
    {"airport": "BOM", "title": "BOM Ops Reference", "snippet": "Peak hour departure spacing is 3 minutes on runway 27."},
    {"airport": "TRV", "title": "TRV Ops Manual", "snippet": "Domestic terminal handles 28 daily departures."},
]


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


# --- CHECKPOINTING (Lakebase via DatabricksPostgresConnection) ----------------


_checkpoint_graph: Any = None


def _build_checkpointer():
    if PostgresSaver is None:
        raise RuntimeError("langgraph-checkpoint-postgres is required on Databricks")
    conn_string = LAKEBASE.get_connection_string()
    saver = PostgresSaver.from_conn_string(conn_string)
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


# --- LLM (Databricks Model Serving via MLflow deploy client) ------------------


def call_llm(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
) -> dict[str, Any]:
    """Invoke the Databricks foundation-model serving endpoint."""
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

    client = get_deploy_client()
    body = client.predict(endpoint=LLM_PRIMARY_ENDPOINT, inputs=payload)

    # Databricks serving returns OpenAI-style choices or raw dict.
    if isinstance(body, dict) and "choices" in body:
        msg = body["choices"][0]["message"]
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}
    if isinstance(body, dict) and "messages" in body:
        msg = body["messages"][-1]
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}
    return {"content": str(body), "tool_calls": []}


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


# --- TOOLS (mock Genie / document search — swap for real UC Genie later) ------


def flight_bot_genie(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    q = query.lower()
    if any(k in q for k in ("flight", "delay", "departure", "arrival", "on-time", "how many")):
        return {
            "source": FLIGHT_BOT_GENIE,
            "airport": airport,
            "data": {
                "flight_count": 142,
                "departures": 89,
                "arrivals": 53,
                "avg_delay_minutes": 18,
            },
        }
    return {"source": FLIGHT_BOT_GENIE, "airport": airport, "data": {}}


def non_aero_dutyfree_genie(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    q = query.lower()
    if any(k in q for k in ("duty", "retail", "revenue", "footfall", "concession")):
        return {
            "source": NON_AERO_DUTYFREE_GENIE,
            "airport": airport,
            "data": {
                "duty_free_revenue_inr": 4_200_000,
                "wow_growth_pct": 6,
                "concessions_active": 38,
                "footfall": 12_400,
            },
        }
    return {"source": NON_AERO_DUTYFREE_GENIE, "airport": airport, "data": {}}


def document_search_tool(query: str, airport: str) -> dict[str, Any]:
    airport = airport.upper()
    snippets = [
        {"title": doc["title"], "snippet": doc["snippet"]}
        for doc in MOCK_DOCUMENTS
        if doc["airport"] == airport
    ]
    return {
        "source": DOCUMENT_SEARCH_TOOL,
        "airport": airport,
        "data": {"snippets": snippets},
    }


TOOL_REGISTRY: dict[str, Any] = {
    FLIGHT_BOT_GENIE: flight_bot_genie,
    NON_AERO_DUTYFREE_GENIE: non_aero_dutyfree_genie,
    DOCUMENT_SEARCH_TOOL: document_search_tool,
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
    """Databricks Agents / Model Serving entrypoint."""

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        if isinstance(request, dict):
            custom = CustomInputs.from_dict(request.get("custom_inputs") or {})
            raw_inputs = list(request.get("input") or request.get("inputs") or [])
        else:
            custom = CustomInputs.from_dict(dict(getattr(request, "custom_inputs", None) or {}))
            raw_inputs = list(
                getattr(request, "input", None)
                or getattr(request, "inputs", None)
                or []
            )

        query = ""
        for msg in reversed(raw_inputs):
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
            if role == "user":
                query = str(content or "")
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


# Databricks Agents packaging entrypoint
AGENT = FlightOpsAgent()
if mlflow is not None:
    try:
        mlflow.models.set_model(AGENT)
    except Exception:
        # Local/unit-test environments may not support set_model; Serving notebooks will.
        pass
