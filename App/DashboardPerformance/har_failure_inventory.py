"""Deterministic HAR failure + slowness inventory for client_error mode.

Ports the local Agent SDK ``inspect_har`` classifier into SupportTools so the
LLM receives structured evidence instead of inventing entry indexes.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

SENSITIVE_HEADER = re.compile(
    r"^(cookie|set-cookie|authorization|proxy-authorization|x-api-key|api-key|"
    r"x-auth-token|x-amz-security-token)$",
    re.I,
)
SENSITIVE_QUERY = re.compile(
    r"(token|auth|password|secret|api[_-]?key|session|cookie|sig|signature)",
    re.I,
)


def sanitize_url(raw: str) -> dict[str, str]:
    try:
        u = urlparse(raw)
        qs = parse_qs(u.query, keep_blank_values=True)
        parts = []
        for key, values in qs.items():
            for value in values:
                redacted = "[REDACTED]" if SENSITIVE_QUERY.search(key) else value
                parts.append(f"{key}={redacted}")
        query = "&".join(parts)
        path = u.path + (f"?{query}" if query else "")
        host = u.netloc or "unknown"
        return {
            "host": host,
            "path": u.path,
            "sanitized_url": f"{u.scheme}://{host}{path}" if u.scheme else path,
        }
    except Exception:
        return {
            "host": "unknown",
            "path": (raw or "")[:120],
            "sanitized_url": "[invalid-url]",
        }


def _header_map(headers: Optional[list]) -> dict[str, str]:
    out: dict[str, str] = {}
    for h in headers or []:
        name = str((h or {}).get("name") or "").lower()
        if name:
            out[name] = str((h or {}).get("value") or "")
    return out


def _decode_body(content: Optional[dict]) -> Optional[str]:
    if not content:
        return None
    text = content.get("text")
    if not text:
        return None
    if content.get("encoding") == "base64":
        try:
            import base64

            return base64.b64decode(text).decode("utf-8", errors="replace")
        except Exception:
            return None
    return text


def extract_operation_name(entry: dict) -> Optional[str]:
    url = ((entry.get("request") or {}).get("url")) or ""
    try:
        qs = parse_qs(urlparse(url).query)
        for key in ("operationName", "op"):
            if key in qs and qs[key]:
                return qs[key][0]
    except Exception:
        pass

    post = ((entry.get("request") or {}).get("postData") or {}).get("text")
    if not post:
        return None
    try:
        body = json.loads(post)
        if isinstance(body, dict) and body.get("operationName"):
            return body["operationName"]
        query = body.get("query") if isinstance(body, dict) else None
        if isinstance(query, str):
            m = re.search(r"\b(query|mutation|subscription)\s+([A-Za-z0-9_]+)", query)
            if m:
                return m.group(2)
    except Exception:
        m = re.search(r'"operationName"\s*:\s*"([^"]+)"', post)
        if m:
            return m.group(1)
    return None


def _pick_request_id(
    req_headers: dict[str, str],
    res_headers: dict[str, str],
    body_text: Optional[str],
) -> Optional[str]:
    for key in ("x-request-id", "request-id", "x-amzn-requestid"):
        if res_headers.get(key):
            return res_headers[key]
    if req_headers.get("x-request-id"):
        return req_headers["x-request-id"]
    if not body_text:
        return None
    try:
        payload = json.loads(body_text)
        if isinstance(payload, dict):
            extensions = payload.get("extensions") or {}
            return extensions.get("requestId") or payload.get("requestId")
    except Exception:
        return None
    return None


def _classify_entry(entry: dict, entry_index: int) -> Optional[dict[str, Any]]:
    response = entry.get("response") or {}
    request = entry.get("request") or {}
    status = response.get("status") or 0
    status_text = response.get("statusText")
    browser_error = response.get("_error")
    sanitized = sanitize_url(request.get("url") or "")
    operation_name = extract_operation_name(entry)
    req_headers = _header_map(request.get("headers"))
    res_headers = _header_map(response.get("headers"))
    body_text = _decode_body(response.get("content"))
    request_id = _pick_request_id(req_headers, res_headers, body_text)
    mime_type = ((response.get("content") or {}).get("mimeType")) or ""
    notes: list[str] = []

    classification = None
    error_text = browser_error
    graphql_status = None

    if status == 0 or (
        browser_error
        and re.search(r"ERR_|TIMEOUT|DNS|ABORTED|BLOCKED", str(browser_error), re.I)
    ):
        classification = "transport"
        error_text = browser_error or status_text or "status 0 / transport failure"
    elif status >= 400:
        classification = "http"
        error_text = f"{status} {status_text or ''}".strip()

    if body_text and (
        re.search(r"json", mime_type or ((request.get("postData") or {}).get("mimeType") or ""), re.I)
        or body_text.strip().startswith("{")
    ):
        try:
            payload = json.loads(body_text)
            if isinstance(payload, dict):
                errors = payload.get("errors")
                extensions = payload.get("extensions") or {}
                graphql_status = extensions.get("status")
                if (isinstance(errors, list) and errors) or (
                    graphql_status and graphql_status not in ("OK", "ok")
                ):
                    classification = "graphql"
                    first = errors[0] if isinstance(errors, list) and errors else {}
                    error_text = (
                        (first.get("message") if isinstance(first, dict) else None)
                        or graphql_status
                        or "GraphQL application error"
                    )
                    notes.append("HTTP response may still be 200 with GraphQL errors")
                elif (
                    classification is None
                    and 200 <= status < 300
                    and (
                        payload.get("error") is not None
                        or (
                            isinstance(payload.get("status"), str)
                            and payload.get("status") not in ("OK", "ok", "success")
                        )
                    )
                ):
                    classification = "application"
                    err = payload.get("error")
                    error_text = (
                        err
                        if isinstance(err, str)
                        else (
                            payload.get("status")
                            if isinstance(payload.get("status"), str)
                            else "application-level error payload"
                        )
                    )
        except Exception:
            pass

    resource_type = entry.get("_resourceType") or ""
    content_size = ((response.get("content") or {}).get("size")) or 0
    if (
        classification is None
        and 200 <= status < 300
        and re.search(r"script|stylesheet|document", resource_type, re.I)
        and (not body_text or len(body_text) == 0)
        and content_size == 0
    ):
        classification = "asset"
        error_text = "empty asset body"

    if classification is None:
        return None

    url = sanitized["sanitized_url"]
    scope_hint = "unknown"
    likely_noise = False
    severity_hint = "degraded"

    if re.search(r"/r/superuser/status", url, re.I) and status == 401:
        notes.append("Often a non-fatal admin capability check")
        likely_noise = True
        scope_hint = "auth_check"
        severity_hint = "noise"
    if re.search(r"launchdarkly\.com|/events/bulk", url, re.I) and status == 429:
        notes.append("Often telemetry throttling, not page-data failure")
        likely_noise = True
        scope_hint = "telemetry"
        severity_hint = "noise"
    if re.search(
        r"google(adservices|analytics|tagmanager)|doubleclick|googlesyndication",
        url,
        re.I,
    ):
        notes.append("Often advertising/analytics noise")
        likely_noise = True
        scope_hint = "ads"
        severity_hint = "noise"
    if operation_name == "MaintenanceNeedsAttentionAssetCount":
        notes.append("Associated with Fleet Overview maintenance/upsell widget")
        likely_noise = True
        scope_hint = "widget"
        severity_hint = "noise"
    if operation_name in (
        "FleetListPage",
        "FleetListMapClusteringComponent",
        "FleetOverview",
        "GetOrganization",
    ):
        scope_hint = "core"

    if not likely_noise:
        if classification == "graphql":
            # GraphQL app errors (often HTTP 200) are high-signal for L1.
            if scope_hint == "unknown":
                scope_hint = "core"
            severity_hint = "fatal_candidate"
        elif classification in ("http", "transport", "application"):
            if status >= 500 or classification == "transport" or scope_hint == "core":
                severity_hint = "fatal_candidate"
            else:
                severity_hint = "degraded"
        elif classification == "asset":
            severity_hint = "degraded"

    return {
        "entryIndex": entry_index,
        "classification": classification,
        "status": status,
        "statusText": status_text,
        "errorText": error_text,
        "sanitizedRequest": f"{request.get('method') or 'GET'} {url}",
        "operationName": operation_name,
        "requestId": request_id,
        "graphqlStatus": graphql_status,
        "pageRef": entry.get("pageref"),
        "durationMs": entry.get("time"),
        "notes": notes,
        "likelyNoise": likely_noise,
        "severityHint": severity_hint,
        "scopeHint": scope_hint,
    }


def _slow_threshold_ms(entry: dict) -> float:
    resource_type = entry.get("_resourceType") or ""
    if re.search(r"xhr|fetch|document", resource_type, re.I):
        return 1500
    if re.search(r"script|stylesheet", resource_type, re.I):
        return 2000
    return 3000


def _phase_ms(timings: dict, name: str) -> float:
    v = timings.get(name, -1)
    if v is None:
        return 0.0
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 else 0.0


def _timing_phases(entry: dict) -> dict[str, float]:
    """Chrome / Google-HAR-Analyzer timing phases (ms)."""
    timings = entry.get("timings") or {}
    connect = _phase_ms(timings, "connect")
    ssl = _phase_ms(timings, "ssl")
    # Match Google/SupportTools browser viewer: split SSL out of connect.
    connect_only = max(0.0, connect - ssl)
    return {
        "blocked": _phase_ms(timings, "blocked"),
        "dns": _phase_ms(timings, "dns"),
        "connect": connect_only,
        "ssl": ssl,
        "send": _phase_ms(timings, "send"),
        "wait": _phase_ms(timings, "wait"),
        "receive": _phase_ms(timings, "receive"),
    }


def _started_epoch_ms(iso: str) -> int:
    if not iso:
        return 0
    try:
        from datetime import datetime

        s = iso.replace("Z", "+00:00")
        return int(datetime.fromisoformat(s).timestamp() * 1000)
    except Exception:
        return 0


def _classify_slow(entry: dict, entry_index: int) -> Optional[dict[str, Any]]:
    duration = entry.get("time") or 0
    if duration < _slow_threshold_ms(entry):
        return None
    request = entry.get("request") or {}
    response = entry.get("response") or {}
    phases = _timing_phases(entry)
    wait = phases["wait"]
    receive = phases["receive"]
    blocked = phases["blocked"]
    sanitized = sanitize_url(request.get("url") or "")
    notes: list[str] = []
    likely = "unspecified"
    if wait >= max(duration * 0.5, 500):
        likely = "server wait (TTFB)"
    elif receive >= max(duration * 0.5, 500):
        likely = "download / large response"
    elif blocked >= max(duration * 0.4, 300):
        likely = "queueing / blocked"
    elif (phases["dns"] + phases["connect"] + phases["ssl"]) > 500:
        likely = "DNS/connect latency"
    size = ((response.get("content") or {}).get("size")) or 0
    if size > 1_000_000:
        notes.append("Response larger than 1MB")
    return {
        "entryIndex": entry_index,
        "sanitizedRequest": f"{request.get('method') or 'GET'} {sanitized['sanitized_url']}",
        "durationMs": duration,
        "waitMs": wait,
        "receiveMs": receive,
        "blockedMs": blocked,
        "dnsMs": phases["dns"],
        "connectMs": phases["connect"],
        "sslMs": phases["ssl"],
        "sendMs": phases["send"],
        "timings": phases,
        "responseSize": size,
        "pageRef": entry.get("pageref"),
        "likelyBottleneck": likely,
        "notes": notes,
    }


def build_failure_inventory(har_data: dict) -> dict[str, Any]:
    """Return metadata, failures, slow requests, and a compact request index."""
    log = har_data.get("log") or har_data
    entries = log.get("entries") or []
    pages = log.get("pages") or []
    request_index = []
    failures = []
    slow_requests = []

    for idx, entry in enumerate(entries):
        request = entry.get("request") or {}
        response = entry.get("response") or {}
        sanitized = sanitize_url(request.get("url") or "")
        phases = _timing_phases(entry)
        request_index.append(
            {
                "entryIndex": idx,
                "pageRef": entry.get("pageref"),
                "startedDateTime": entry.get("startedDateTime"),
                "method": request.get("method") or "GET",
                "host": sanitized["host"],
                "path": sanitized["path"],
                "sanitizedUrl": sanitized["sanitized_url"],
                "operationName": extract_operation_name(entry),
                "status": response.get("status") or 0,
                "statusText": response.get("statusText"),
                "mimeType": ((response.get("content") or {}).get("mimeType")),
                "durationMs": entry.get("time"),
                "responseSize": ((response.get("content") or {}).get("size")),
                "resourceType": entry.get("_resourceType"),
                "timings": phases,
            }
        )
        failure = _classify_entry(entry, idx)
        if failure:
            failure["timings"] = phases
            failures.append(failure)
        slow = _classify_slow(entry, idx)
        if slow:
            slow_requests.append(slow)

    slow_requests.sort(key=lambda row: row["durationMs"], reverse=True)
    severity = {
        "graphql": 0,
        "http": 1,
        "transport": 2,
        "application": 3,
        "asset": 4,
        "other": 5,
    }
    failures.sort(
        key=lambda row: (
            severity.get(row.get("classification"), 9),
            -(row.get("durationMs") or 0),
        )
    )
    started = sorted(
        [e.get("startedDateTime") for e in entries if e.get("startedDateTime")]
    )
    creator = (log.get("creator") or {}).get("name")
    browser = (log.get("browser") or {}).get("name")

    # Keep AI prompts small on large captures so results return sooner.
    max_failures = 40
    max_slow = 20
    max_index = 60
    notes = []
    if len(failures) > max_failures:
        notes.append(
            f"Showing top {max_failures} of {len(failures)} failures (by severity)."
        )
    if len(slow_requests) > max_slow:
        notes.append(
            f"Showing top {max_slow} of {len(slow_requests)} slow requests."
        )

    inventory = {
        "creator": creator,
        "browser": browser,
        "pageCount": len(pages),
        "entryCount": len(entries),
        "pages": [
            {
                "id": p.get("id"),
                "title": p.get("title"),
                "startedDateTime": p.get("startedDateTime"),
                "onContentLoadMs": (p.get("pageTimings") or {}).get("onContentLoad"),
                "onLoadMs": (p.get("pageTimings") or {}).get("onLoad"),
            }
            for p in pages
        ],
        "captureWindow": (
            {"start": started[0], "end": started[-1]} if started else None
        ),
        "failureCount": len(failures),
        "slowRequestCount": len(slow_requests),
        "failures": failures[:max_failures],
        "failuresTruncated": len(failures) > max_failures,
        "slowRequests": slow_requests[:max_slow],
        "requestIndex": request_index[:max_index],
        "requestIndexTruncated": len(request_index) > max_index,
        "notes": notes,
    }
    inventory["evidenceWaterfall"] = build_evidence_waterfall(
        har_data, inventory, max_rows=40
    )
    return inventory


# Google HAR Analyzer / Chrome DevTools phase colors (also used by SupportTools
# Browser Related Issues viewer).
WATERFALL_PHASES = (
    ("blocked", "Blocked", "#cfd8dc"),
    ("dns", "DNS", "#8e24aa"),
    ("connect", "Connect", "#fb8c00"),
    ("ssl", "SSL", "#d81b60"),
    ("send", "Send", "#26c6da"),
    ("wait", "Wait (TTFB)", "#1e88e5"),
    ("receive", "Receive", "#43a047"),
)

_CORE_OPS = {
    "FleetListPage",
    "FleetListMapClusteringComponent",
    "FleetOverview",
    "GetOrganization",
}


def build_evidence_waterfall(
    har_data: dict,
    inventory: Optional[dict] = None,
    max_rows: int = 40,
) -> dict[str, Any]:
    """Compact Google-style waterfall for Client Error results.

    Includes: every failure, every slow request, and successful core GraphQL
    ops that prove the page mostly loaded. Same phase model as the Browser
    Related Issues viewer / Google HAR Analyzer.
    """
    log = har_data.get("log") or har_data
    entries = log.get("entries") or []
    inventory = inventory or {}
    failure_idxs = {
        f.get("entryIndex") for f in (inventory.get("failures") or []) if f.get("entryIndex") is not None
    }
    slow_idxs = {
        s.get("entryIndex") for s in (inventory.get("slowRequests") or []) if s.get("entryIndex") is not None
    }
    failure_by_idx = {
        f.get("entryIndex"): f for f in (inventory.get("failures") or [])
    }

    selected: list[dict[str, Any]] = []
    seen = set()

    def _append(idx: int, roles: list[str]) -> None:
        if idx in seen or idx < 0 or idx >= len(entries):
            return
        seen.add(idx)
        entry = entries[idx]
        request = entry.get("request") or {}
        response = entry.get("response") or {}
        sanitized = sanitize_url(request.get("url") or "")
        status = response.get("status") or 0
        duration = entry.get("time") or 0
        phases = _timing_phases(entry)
        op = extract_operation_name(entry)
        fail = failure_by_idx.get(idx) or {}
        flags = list(roles)
        if status == 0:
            flags.append("failed")
        elif status >= 500:
            flags.append("server-error")
        elif status >= 400:
            flags.append("client-error")
        if duration >= 1000:
            flags.append("slow")
        url_l = (request.get("url") or "").lower()
        if "graphql" in url_l or "gql" in url_l or bool(op):
            flags.append("graphql")
        if fail.get("likelyNoise"):
            flags.append("noise")
        if op in _CORE_OPS:
            flags.append("core")
        selected.append(
            {
                "i": idx,
                "started": entry.get("startedDateTime") or "",
                "t": _started_epoch_ms(entry.get("startedDateTime") or ""),
                "time": round(float(duration), 1),
                "status": status,
                "method": request.get("method") or "GET",
                "url": sanitized["sanitized_url"][:500],
                "domain": sanitized["host"],
                "page": entry.get("pageref") or "",
                "operationName": op,
                "tim": {k: round(v, 1) for k, v in phases.items()},
                "flags": sorted(set(flags)),
                "likelyNoise": bool(fail.get("likelyNoise")),
                "severityHint": fail.get("severityHint"),
                "scopeHint": fail.get("scopeHint")
                or ("core" if op in _CORE_OPS else "unknown"),
                "errorText": fail.get("errorText"),
                "requestId": fail.get("requestId"),
            }
        )

    for idx in sorted(failure_idxs):
        _append(int(idx), ["failure"])
    for idx in sorted(slow_idxs):
        _append(int(idx), ["slow"])

    # Successful core ops — context Google-style analyzers keep visible.
    for idx, entry in enumerate(entries):
        op = extract_operation_name(entry)
        if op not in _CORE_OPS:
            continue
        status = ((entry.get("response") or {}).get("status")) or 0
        if idx in failure_idxs:
            continue
        if 200 <= status < 300:
            _append(idx, ["core-ok"])

    selected.sort(key=lambda r: (r.get("t") or 0, r.get("i") or 0))
    truncated = len(selected) > max_rows
    selected = selected[:max_rows]

    min_t = min((r["t"] for r in selected if r.get("t")), default=0)
    max_end = max(
        ((r.get("t") or 0) + (r.get("time") or 0) for r in selected),
        default=0,
    )
    max_time = max((r.get("time") or 0 for r in selected), default=0)

    return {
        "phases": [
            {"key": k, "label": lab, "color": col} for k, lab, col in WATERFALL_PHASES
        ],
        "entries": selected,
        "truncated": truncated,
        "maxRows": max_rows,
        "scaleMs": max(max_end - min_t, max_time, 1),
        "minStartMs": min_t,
        "legendNote": (
            "Phase colors match Google HAR Analyzer / Chrome DevTools "
            "(Blocked, DNS, Connect, SSL, Send, Wait/TTFB, Receive)."
        ),
    }
