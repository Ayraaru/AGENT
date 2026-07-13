"""Global configuration for the flight operations chatbot (Databricks-native)."""

from __future__ import annotations

import os
import time
from typing import Any

# ---------------------------------------------------------------------------
# Serving / LLM
# ---------------------------------------------------------------------------

LLM_PRIMARY_ENDPOINT = os.getenv(
    "LLM_PRIMARY_ENDPOINT",
    "databricks-meta-llama-3-3-70b-instruct",
)
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# ---------------------------------------------------------------------------
# Lakebase / Postgres checkpointing
# ---------------------------------------------------------------------------

LAKEBASE_INSTANCE_NAME = os.getenv("LAKEBASE_INSTANCE_NAME", "")
LAKEBASE_DATABASE = os.getenv("LAKEBASE_DATABASE", "databricks_postgres")
LAKEBASE_HOST = os.getenv("LAKEBASE_HOST", "")
LAKEBASE_PORT = os.getenv("LAKEBASE_PORT", "5432")
LAKEBASE_USER = os.getenv("LAKEBASE_USER", "")
# Optional static fallback; preferred path uses DatabricksPostgresConnection OAuth.
LAKEBASE_CONN_STRING = os.getenv("LAKEBASE_CONN_STRING", "")

# ---------------------------------------------------------------------------
# Tool names (globals)
# ---------------------------------------------------------------------------

FLIGHT_BOT_GENIE = "flight_bot_genie"
NON_AERO_DUTYFREE_GENIE = "non_aero_dutyfree_genie"
DOCUMENT_SEARCH_TOOL = "document_search_tool"
GENIE_TOOLS = frozenset({FLIGHT_BOT_GENIE, NON_AERO_DUTYFREE_GENIE})

TOOLS: list[dict[str, Any]] = [
    {
        "name": FLIGHT_BOT_GENIE,
        "description": (
            "Flight operations metrics: delays, flight counts, on-time performance. "
            "Prefer this for ops metrics before document search."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
    {
        "name": NON_AERO_DUTYFREE_GENIE,
        "description": (
            "Non-aeronautical retail metrics: duty-free revenue, footfall, concessions. "
            "Prefer this for retail metrics before document search."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
    {
        "name": DOCUMENT_SEARCH_TOOL,
        "description": (
            "Search airport ops documents; returns chunks (title + snippet). "
            "Use when Genie cannot answer (policies, manuals, contingency plans)."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "User question"}},
            "required": ["query"],
        },
    },
]

# ---------------------------------------------------------------------------
# Prompts (globals)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Databricks clients
# ---------------------------------------------------------------------------

_workspace_client: Any = None
_deploy_client: Any = None


def get_workspace_client():
    """Databricks WorkspaceClient using notebook / Model Serving identity."""
    global _workspace_client
    if _workspace_client is None:
        from databricks.sdk import WorkspaceClient

        _workspace_client = WorkspaceClient()
    return _workspace_client


def get_deploy_client():
    """MLflow Databricks deployments client for serving-endpoint invocations."""
    global _deploy_client
    if _deploy_client is None:
        from mlflow.deployments import get_deploy_client as _get_deploy_client

        _deploy_client = _get_deploy_client("databricks")
    return _deploy_client


class DatabricksPostgresConnection:
    """Lakebase / Postgres credentials via Databricks WorkspaceClient OAuth.

    Do not change the public method signatures used by the agent:
    get_raw_connection(), get_connection_string(), refresh_credentials().
    """

    def __init__(
        self,
        instance_name: str | None = None,
        database: str | None = None,
        host: str | None = None,
        port: str | None = None,
        user: str | None = None,
    ):
        self.instance_name = instance_name or LAKEBASE_INSTANCE_NAME
        self.database = database or LAKEBASE_DATABASE
        self.host = host or LAKEBASE_HOST
        self.port = port or LAKEBASE_PORT
        self.user = user or LAKEBASE_USER
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    def refresh_credentials(self) -> None:
        """Refresh OAuth token used for Lakebase Postgres auth."""
        w = get_workspace_client()
        # Prefer database_instances API when available on the workspace.
        if self.instance_name and hasattr(w, "database_instances"):
            cred = w.database_instances.generate_database_credential(
                request_id=f"flight-ops-{int(time.time())}",
                instance_names=[self.instance_name],
            )
            self._token = getattr(cred, "token", None) or getattr(cred, "credential", None)
            # Tokens are short-lived; refresh a minute early.
            self._token_expires_at = time.time() + 55 * 60
            return

        # Fallback: use the active Databricks API token from the workspace client config.
        cfg = w.config
        self._token = cfg.token or getattr(cfg, "password", None)
        self._token_expires_at = time.time() + 30 * 60

    def get_connection_string(self) -> str:
        """Return a Postgres URI suitable for PostgresSaver / psycopg."""
        if LAKEBASE_CONN_STRING:
            return LAKEBASE_CONN_STRING

        if not self._token or time.time() >= self._token_expires_at:
            self.refresh_credentials()

        if not self.host or not self.user or not self._token:
            raise RuntimeError(
                "Lakebase connection not configured. Set LAKEBASE_CONN_STRING "
                "or LAKEBASE_HOST / LAKEBASE_USER / LAKEBASE_INSTANCE_NAME."
            )

        from urllib.parse import quote_plus

        user = quote_plus(self.user)
        password = quote_plus(self._token)
        return (
            f"postgresql://{user}:{password}@{self.host}:{self.port}/"
            f"{self.database}?sslmode=require"
        )

    def get_raw_connection(self):
        """Return a live psycopg/psycopg2 connection to Lakebase."""
        conn_str = self.get_connection_string()
        try:
            import psycopg

            return psycopg.connect(conn_str)
        except ImportError:
            import psycopg2

            return psycopg2.connect(conn_str)


# Shared Lakebase connection helper for the agent process.
LAKEBASE = DatabricksPostgresConnection()
