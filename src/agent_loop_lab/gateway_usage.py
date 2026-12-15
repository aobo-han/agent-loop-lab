"""Read the MiniMax relay's optional, nonstandard quota endpoint."""

from __future__ import annotations

from typing import Any


class GatewayUsageError(RuntimeError):
    """A safe-to-display quota failure without credentials or response bodies."""


def fetch_token_usage(
    base_url: str, api_key: str, *, client: Any | None = None
) -> dict[str, str | int]:
    if not base_url.strip() or not api_key.strip():
        raise ValueError("OPENAI_BASE_URL and OPENAI_API_KEY are required")
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI extra: pip install -e '.[openai]'") from exc

    owned = client is None
    session = client if client is not None else httpx.Client()
    try:
        response = session.get(
            base_url.rstrip("/") + "/token/usage",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10.0,
            follow_redirects=False,
        )
        if response.status_code != 200:
            raise GatewayUsageError(f"Quota endpoint returned HTTP {response.status_code}")
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("status") not in ("active", "destroyed"):
            raise GatewayUsageError("Quota endpoint returned an invalid status")
        result: dict[str, str | int] = {"status": payload["status"]}
        for field in ("quota_tokens", "used_tokens", "remaining_tokens", "request_count"):
            value = payload.get(field)
            if type(value) is not int or value < 0:
                raise GatewayUsageError(f"Quota endpoint returned invalid {field}")
            result[field] = value
        return result
    except (httpx.RequestError, ValueError) as exc:
        raise GatewayUsageError(f"Quota query failed ({type(exc).__name__})") from None
    finally:
        if owned:
            session.close()
