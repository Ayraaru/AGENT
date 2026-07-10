"""Global configuration for the flight operations chatbot."""

import os

LLM_PRIMARY_ENDPOINT = os.getenv("LLM_PRIMARY_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
LAKEBASE_CONN_STRING = os.getenv("LAKEBASE_CONN_STRING", "")
USE_MOCK_LLM = os.getenv("USE_MOCK_LLM", "true").lower() == "true"
