"""Tests for flight_ops_agent — extract → Genie-first tool → format, with docs fallback."""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flight_ops_agent as agent


def _default_formatted(title: str = "Q", paragraph: str = "A") -> dict:
    return {
        "text_blocks": [
            {"type": "title", "content": title},
            {"type": "paragraph", "content": paragraph},
        ],
        "datatable": [],
        "charts": [],
        "followup_questions": [],
    }


def _llm_flow(
    tool: str,
    airport: str,
    formatted: dict | None = None,
    query: str = "user query",
    extracted: list[str] | None = None,
) -> list[dict]:
    """Build call_llm side_effect: airport extract → tool pick → format JSON."""
    extract_codes = extracted if extracted is not None else ([airport] if airport else [])
    steps: list[dict] = [{"content": json.dumps(extract_codes), "tool_calls": []}]
    if formatted is not None:
        steps.append({
            "content": "",
            "tool_calls": [{"function": {"name": tool, "arguments": json.dumps({"query": query})}}],
        })
        steps.append({"content": json.dumps(formatted), "tool_calls": []})
    return steps


class FlightOpsAgentTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {"USE_MOCK_LLM": "true"}, clear=False)
        self._env.start()
        self._checkpoint_store: dict[str, list[dict[str, str]]] = {}

        def _load(tid: str) -> list[dict[str, str]]:
            return list(self._checkpoint_store.get(tid, []))

        def _save(tid: str, messages: list[dict[str, str]]) -> None:
            self._checkpoint_store[tid] = list(messages)

        self._checkpoint_patch = patch.multiple(
            agent,
            load_checkpoint=_load,
            save_checkpoint=_save,
        )
        self._checkpoint_patch.start()

    def tearDown(self):
        self._checkpoint_patch.stop()
        self._env.stop()

    def _predict(self, query: str, custom_inputs: dict, llm_side_effect: list[dict]) -> dict:
        with patch.object(agent, "call_llm", side_effect=llm_side_effect):
            return agent.FlightOpsAgent().predict(
                {"inputs": [{"role": "user", "content": query}], "custom_inputs": custom_inputs}
            )

    def _assert_message_shape(self, result: dict, uid: str) -> None:
        self.assertEqual(result["type"], "message")
        self.assertEqual(result["role"], "assistant")
        self.assertEqual(result["id"], uid)
        blocks = result["custom_outputs"]["text_blocks"]
        self.assertEqual(blocks[0]["type"], "title")
        self.assertEqual(blocks[1]["type"], "paragraph")
        self.assertIsInstance(result["custom_outputs"]["datatable"], list)
        self.assertIsInstance(result["custom_outputs"]["charts"], list)
        self.assertIsInstance(result["custom_outputs"]["followup_questions"], list)

    def test_cross_airport_authorized_bom_code(self):
        uid = "u1"
        query = "How many flights in BOM?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"BOM": ["ops"], "TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t1",
            },
            _llm_flow(
                "flight_bot_genie",
                "BOM",
                _default_formatted("How many flights in BOM?", "There are 142 flights at BOM today."),
                query=query,
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("142 flights", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_cross_airport_authorized_mumbai_alias(self):
        uid = "u1"
        query = "How many flights in Mumbai?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"BOM": ["ops"], "TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t2",
            },
            _llm_flow(
                "flight_bot_genie",
                "BOM",
                _default_formatted("Flights in Mumbai", "BOM has 142 flights scheduled today."),
                query=query,
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("142 flights", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_cross_airport_denied(self):
        uid = "u1"
        query = "How many flights in BOM?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t3",
            },
            _llm_flow("flight_bot_genie", "BOM", query=query),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("BOM", result["custom_outputs"]["text_blocks"][1]["content"])
        self.assertIn("not authorised", result["custom_outputs"]["text_blocks"][1]["content"].lower())

    def test_fallback_to_selected_airport(self):
        uid = "u1"
        query = "What is the delay status?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t4",
            },
            _llm_flow(
                "flight_bot_genie",
                "TRV",
                _default_formatted("Delay status", "TRV has an average delay of 18 minutes."),
                query=query,
                extracted=[],
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("18 minutes", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_dutyfree_genie(self):
        uid = "u1"
        query = "What is the duty free revenue at DEL?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"DEL": ["ops", "retail"]},
                "selected_airport": "DEL",
                "session_id": "t5",
            },
            _llm_flow(
                "non_aero_dutyfree_genie",
                "DEL",
                _default_formatted("Duty free revenue at DEL", "DEL duty-free revenue is INR 4.2M."),
                query=query,
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("4.2M", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_document_search_when_llm_picks_docs(self):
        uid = "u1"
        query = "What is the contingency plan for runway maintenance at DEL?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"DEL": ["ops"]},
                "selected_airport": "DEL",
                "session_id": "t6",
            },
            _llm_flow(
                "document_search_tool",
                "DEL",
                _default_formatted(
                    "Contingency plan",
                    "During runway maintenance, ground teams coordinate gate reassignments.",
                ),
                query=query,
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("runway maintenance", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_genie_empty_falls_back_to_document_search(self):
        """Genie chosen but empty data → document_search_tool chunks used for format."""
        uid = "u1"
        query = "What is the contingency plan at DEL?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"DEL": ["ops"]},
                "selected_airport": "DEL",
                "session_id": "t9",
            },
            _llm_flow(
                "flight_bot_genie",
                "DEL",
                _default_formatted(
                    "Contingency plan at DEL",
                    "During runway maintenance, ground teams coordinate gate reassignments.",
                ),
                query=query,
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("runway maintenance", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_multi_turn_checkpoint(self):
        custom = {
            "uid": "u1",
            "user_airport_dashboard_mapping": {"BOM": ["ops"], "TRV": ["ops"]},
            "selected_airport": "TRV",
            "session_id": "t7",
        }
        flow = (
            _llm_flow(
                "flight_bot_genie",
                "BOM",
                _default_formatted("Flights at BOM", "142 flights at BOM."),
                query="How many flights in BOM?",
            )
            + _llm_flow(
                "flight_bot_genie",
                "TRV",
                _default_formatted("Delays", "18 minute average delay at TRV."),
                query="Any departure delays?",
                extracted=[],
            )
        )
        with patch.object(agent, "call_llm", side_effect=flow):
            agent.FlightOpsAgent().predict(
                {"inputs": [{"role": "user", "content": "How many flights in BOM?"}], "custom_inputs": custom}
            )
            agent.FlightOpsAgent().predict(
                {"inputs": [{"role": "user", "content": "Any departure delays?"}], "custom_inputs": custom}
            )
        history = agent.load_checkpoint("t7")
        self.assertEqual(len(history), 4)

    def test_empty_query(self):
        result = agent.FlightOpsAgent().predict(
            {
                "inputs": [],
                "custom_inputs": {"uid": "u1", "user_airport_dashboard_mapping": {}, "selected_airport": "", "session_id": ""},
            }
        )
        self.assertEqual(result["type"], "message")
        self.assertIn("Please provide a question", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_airport_extract_bombay_via_predict(self):
        """Extract step resolves Bombay → BOM and authorizes against mapping."""
        uid = "u1"
        query = "How many flights in Bombay?"
        result = self._predict(
            query,
            {
                "uid": uid,
                "user_airport_dashboard_mapping": {"BOM": ["ops"], "TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t10",
            },
            _llm_flow(
                "flight_bot_genie",
                "BOM",
                _default_formatted("Flights in Bombay", "BOM has 142 flights."),
                query=query,
                extracted=["BOM"],
            ),
        )
        self._assert_message_shape(result, uid)
        self.assertIn("142 flights", result["custom_outputs"]["text_blocks"][1]["content"])

    def test_unauthorized_not_saved_to_checkpoint(self):
        self._predict(
            "How many flights in BOM?",
            {
                "uid": "u1",
                "user_airport_dashboard_mapping": {"TRV": ["ops"]},
                "selected_airport": "TRV",
                "session_id": "t8",
            },
            _llm_flow("flight_bot_genie", "BOM", query="How many flights in BOM?"),
        )
        self.assertEqual(agent.load_checkpoint("t8"), [])


if __name__ == "__main__":
    unittest.main()
