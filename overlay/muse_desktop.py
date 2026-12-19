"""Desktop service contract. Leave chat streaming to vLLM, with bearer auth on all private routes."""

import hmac
import os
import re

from starlette.responses import JSONResponse, Response


# Retain the existing load probes while also exporting all native vLLM metrics.
METRICS = {
    "num_requests_running": "requests_processing",
    "num_requests_waiting": "requests_deferred",
    "prompt_tokens_total": "prompt_tokens_total",
    "prefix_cache_hits_total": "prompt_tokens_cached_total",
    "generation_tokens_total": "tokens_predicted_total",
    "request_prefill_time_seconds_sum": "prompt_seconds_total",
    "request_decode_time_seconds_sum": "tokens_predicted_seconds_total",
    "spec_decode_num_drafts_total": "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total": "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total": "spec_decode_num_accepted_tokens_total",
}


def with_legacy_metrics(data):
    values = {}
    for metric, value in re.findall(
        rb"^vllm:(\w+)(?:\{[^\n]*?\})? ([0-9.eE+-]+)$", data, re.M
    ):
        alias = METRICS.get(metric.decode("ascii"))
        if alias:
            values[alias] = values.get(alias, 0.0) + float(value)
    legacy = "".join(f"llamacpp:{name} {value}\n" for name, value in values.items())
    return data.rstrip(b"\n") + b"\n" + legacy.encode()


class DesktopAPI:
    def __init__(self, app):
        self.app = app
        self.token = os.environ["VLLM_API_KEY"].strip().encode()
        if not self.token:
            raise RuntimeError("A nonempty server key is required")

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope["path"]
        health = (
            scope["type"] == "http" and path == "/health" and scope["method"] == "GET"
        )
        if not health:
            auth = dict(scope["headers"]).get(b"authorization", b"")
            scheme, _, secret = auth.partition(b" ")
            if scheme.lower() != b"bearer" or not hmac.compare_digest(
                secret, self.token
            ):
                if scope["type"] == "websocket":
                    return await send({"type": "websocket.close", "code": 1008})
                return await JSONResponse({"error": "Unauthorized"}, status_code=401)(
                    scope, receive, send
                )
        if scope["type"] != "http" or not (health or path == "/metrics"):
            return await self.app(scope, receive, send)
        # Only these two small non-streaming endpoints are collected. Preserve failed probes.
        events = []

        async def collect(event):
            events.append(event)

        await self.app(scope, receive, collect)
        if not events or events[0].get("status") != 200:
            for event in events:
                await send(event)
            return
        if health:
            return await JSONResponse({"status": "ok"})(scope, receive, send)
        headers = dict(events[0]["headers"])
        if b"content-encoding" in headers:
            for event in events:
                await send(event)
            return
        data = b"".join(e.get("body", b"") for e in events)
        content_type = headers.get(b"content-type", b"text/plain").decode("latin-1")
        await Response(
            with_legacy_metrics(data), headers={"content-type": content_type}
        )(scope, receive, send)
