from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent_loop_lab import Agent, ModelResponse, build_default_registry
from agent_loop_lab.api import create_app


class FinalModel:
    def respond(self, messages, tools):
        return ModelResponse.final("ok")


class MemoryRevisionApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(lambda: Agent(FinalModel(), build_default_registry())))
        self.addCleanup(self.client.close)
        self.path = "/v1/sessions/owner/memories"
        response = self.client.post(self.path, json={
            "category": "fact", "content": "Port 4817", "memory_id": "port",
            "valid_from": "2026-01-01T00:00:00Z", "expires_at": "2028-01-01T00:00:00Z",
            "source_event_ids": ["event.original"],
        })
        self.assertEqual(response.status_code, 201)

    def test_revision_boundary_audit_and_unchanged_fact(self):
        self.client.post(self.path, json={"category": "fact", "content": "Owner Mira",
                                         "valid_from": "2026-01-01T00:00:00Z"})
        response = self.client.post(self.path + "/port/revisions", json={
            "content": "Port 5918", "effective_at": "2027-01-01T00:00:00Z",
            "source_event_ids": ["event.correction"],
        })
        self.assertEqual(response.status_code, 201)
        new = response.json()
        self.assertEqual(new["supersedes_id"], "port")
        self.assertNotEqual(new["memory_id"], "port")
        before = self.client.get(self.path, params={"as_of": "2026-12-31T23:59:59Z"}).json()
        at = self.client.get(self.path, params={"as_of": "2027-01-01T00:00:00Z"}).json()
        after = self.client.get(self.path, params={"as_of": "2027-01-01T00:00:01Z"}).json()
        self.assertEqual({r["content"] for r in before["memories"]}, {"Port 4817", "Owner Mira"})
        for payload in (at, after):
            self.assertEqual({r["content"] for r in payload["memories"]}, {"Port 5918", "Owner Mira"})
        old = self.client.get(self.path + "/port").json()
        self.assertEqual(old["source_event_ids"], ["event.original"])
        self.assertEqual(old["expires_at"], new["valid_from"])
        search = self.client.get(self.path, params={"query": "Port", "as_of": "2027-01-01T00:00:00Z"}).json()
        self.assertEqual([r["content"] for r in search["memories"]], ["Port 5918"])

    def test_revision_conflicts_and_owner_scope(self):
        body = {"content": "Port 5918", "effective_at": "2027-01-01T00:00:00Z"}
        self.assertEqual(self.client.post(self.path + "/port/revisions", json=body).status_code, 201)
        self.assertEqual(self.client.post(self.path + "/port/revisions", json=body).status_code, 409)
        self.assertEqual(self.client.post("/v1/sessions/other/memories/port/revisions", json=body).status_code, 409)
        self.assertEqual(self.client.get("/v1/sessions/other/memories/port").status_code, 404)

    def test_invalid_timestamps_and_intervals_do_not_change_original(self):
        for instant in ("2027-01-01T00:00:00", "2025-01-01T00:00:00Z", "2028-01-01T00:00:00Z"):
            with self.subTest(instant=instant):
                response = self.client.post(self.path + "/port/revisions", json={
                    "content": "Port 5918", "effective_at": instant})
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get(self.path, params={"as_of": "2027-01-01T00:00:00"}).status_code, 400)
        old = self.client.get(self.path + "/port").json()
        self.assertTrue(old["expires_at"].startswith("2028-01-01"))


if __name__ == "__main__":
    unittest.main()
