"""Probe all live Gemini 2.5 & 3.x models via $GEMINI_API_KEY_RAW and save JSON report.

Never prints or logs any API key material.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

CANDIDATE_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]


def main() -> None:
    key = os.environ.get("GEMINI_API_KEY_RAW") or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY_RAW / GEMINI_API_KEY")

    client = httpx.Client(timeout=45.0)
    list_resp = client.get(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
        headers={"x-goog-api-key": key},
    )
    list_resp.raise_for_status()
    all_models = list_resp.json().get("models", [])
    listed_names = sorted(
        m.get("name", "").replace("models/", "")
        for m in all_models
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and any(k in m.get("name", "") for k in ("gemini-2.5", "gemini-3"))
    )

    probes: List[Dict[str, Any]] = []
    schema = {
        "type": "OBJECT",
        "properties": {"action": {"type": "STRING"}, "text": {"type": "STRING"}},
        "required": ["action"],
    }
    for model in CANDIDATE_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": 'Reply with JSON: {"action": "done", "text": "ok"}'}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        t0 = time.perf_counter()
        try:
            r = client.post(url, headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=payload)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if r.status_code == 200:
                d = r.json()
                c = d.get("candidates", [{}])[0]
                parts = c.get("content", {}).get("parts", [])
                txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                usage = d.get("usageMetadata", {})
                ok_json = False
                try:
                    obj = json.loads(txt)
                    ok_json = isinstance(obj, dict) and obj.get("action") == "done"
                except Exception:
                    ok_json = False
                probes.append({
                    "model": model,
                    "live": True,
                    "json_schema_ok": ok_json,
                    "latency_ms": lat_ms,
                    "finish_reason": c.get("finishReason", ""),
                    "thought_tokens": int(usage.get("thoughtsTokenCount", 0)),
                })
            else:
                probes.append({"model": model, "live": False, "http_status": r.status_code, "latency_ms": lat_ms})
        except Exception as exc:
            probes.append({"model": model, "live": False, "error": type(exc).__name__})

    out = {
        "endpoint": "generativelanguage.googleapis.com/v1beta",
        "total_listed_gemini_25_3x": len(listed_names),
        "listed_models": listed_names,
        "live_probes": probes,
    }
    out_path = Path("research/browser150m/out/frontier_gemini_model_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}: {sum(1 for p in probes if p.get('live'))}/{len(probes)} candidate models LIVE.")
    for p in probes:
        print(" ", p)


if __name__ == "__main__":
    main()
