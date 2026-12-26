from __future__ import annotations

import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import agent_loop_lab.api as api
from agent_loop_lab import Agent, ModelResponse, build_default_registry
from agent_loop_lab.api import create_app


class FinalModel:
    def respond(self, messages, tools):
        return ModelResponse.final("ok")


class MemoryTimestampBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(
            create_app(lambda: Agent(FinalModel(), build_default_registry()))
        )
        self.addCleanup(self.client.close)
        self.path = "/v1/sessions/owner/memories"
        response = self.client.post(
            self.path,
            json={
                "category": "fact",
                "content": "Port 4817",
                "memory_id": "port",
                "valid_from": "2026-01-01T00:00:00Z",
            },
        )
        self.assertEqual(response.status_code, 201, response.text)

    def test_create_timestamp_offset_overflow_is_invalid_memory(self):
        response = self.client.post(
            self.path,
            json={
                "category": "fact",
                "content": "Boundary timestamp",
                "valid_from": "0001-01-01T00:00:00+01:00",
            },
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"]["code"], "invalid_memory")

    def test_revision_timestamp_offset_overflow_does_not_change_original(self):
        response = self.client.post(
            self.path + "/port/revisions",
            json={
                "content": "Port 5918",
                "effective_at": "9999-12-31T23:59:59-01:00",
            },
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"]["code"], "invalid_memory")

        original = self.client.get(self.path + "/port")
        self.assertEqual(original.status_code, 200, original.text)
        self.assertEqual(original.json()["content"], "Port 4817")
        self.assertIsNone(original.json()["expires_at"])

    def test_as_of_timestamp_offset_overflow_is_invalid_query(self):
        response = self.client.get(
            self.path,
            params={"as_of": "0001-01-01T00:00:00+01:00"},
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"]["code"], "invalid_memory_query")


class AgentFactoryBoundaryTests(unittest.TestCase):
    def test_factory_failures_are_server_errors(self):
        for error in (ValueError("invalid timeout"), RuntimeError("missing client")):
            with self.subTest(error_type=type(error).__name__):
                def failing_factory(error: Exception = error):
                    raise error

                client = TestClient(create_app(failing_factory))
                self.addCleanup(client.close)
                response = client.post(
                    "/v1/chat",
                    json={"session_id": "configuration", "message": "hello"},
                )
                self.assertEqual(response.status_code, 500, response.text)
                self.assertEqual(
                    response.json()["detail"]["code"],
                    "agent_configuration_error",
                )

    def test_invalid_context_strategy_precedes_model_client_creation(self):
        with mock.patch.dict(
            os.environ,
            {
                "AGENT_CONTEXT_STRATEGY": "invalid",
                "AGENT_MODEL_TIMEOUT_SECONDS": "30",
            },
        ):
            with mock.patch.object(
                api, "model_api_from_env", return_value="responses"
            ):
                with mock.patch.object(
                    api,
                    "ContextManager",
                    side_effect=ValueError("unsupported context strategy"),
                ) as context_factory:
                    with mock.patch.object(
                        api, "build_default_registry", return_value=object()
                    ):
                        with mock.patch.object(
                            api, "async_model_from_env"
                        ) as model_factory:
                            with self.assertRaisesRegex(
                                ValueError, "unsupported context strategy"
                            ):
                                api._default_agent_factory()

        self.assertEqual(context_factory.call_args.kwargs["strategy"], "invalid")
        model_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
