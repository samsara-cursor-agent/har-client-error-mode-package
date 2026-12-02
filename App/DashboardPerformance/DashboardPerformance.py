"""
Dashboard Performance Analyzer Tool

Analyzes HAR (HTTP Archive) files captured from Samsara dashboards to identify
performance bottlenecks. Uses AI (OpenAI ChatGPT or Google Gemini) to provide
root-cause analysis and recommendations.

Categories of analysis:
  - Network issues (DNS, SSL, connection latency)
  - Server-side issues (slow API responses, GraphQL bottlenecks)
  - Client/Browser issues (large payloads, excessive requests, render-blocking)
"""

import json
import re
import time
import os
from datetime import datetime
from typing import Optional, Tuple
from urllib.parse import urlparse, parse_qs
import base64

import httpx
from openai import OpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIError

from App.config import my_config, AI_MODELS
from App.logger_config import logger
from App.DashboardPerformance.client_error_prompts import (
    CLIENT_ERROR_DEFAULT_PROMPT,
    CLIENT_ERROR_SYSTEM_PROMPT,
)
from App.DashboardPerformance.har_failure_inventory import build_failure_inventory
from App.DashboardPerformance.har_upload import extract_har_text


MAX_HAR_SIZE_MB = 100
MAX_SUMMARY_CHARS = 120_000
# Smaller prompt budget so large HARs return Client Error results faster.
MAX_CLIENT_ERROR_PROMPT_CHARS = 45_000

# Cap on the number of entries embedded into the browser (waterfall) viewer to
# keep the results page payload bounded for very large HAR captures.
MAX_BROWSER_ENTRIES = 5000

SYSTEM_PROMPT = (
    "You are a Samsara support escalation engineer who analyzes HAR files to "
    "diagnose dashboard slowness. Your audience is a support agent who needs to "
    "quickly tell the customer what is wrong and what to do about it.\n\n"
    "Rules:\n"
    "- Be CONCISE. Lead with the verdict, not background.\n"
    "- Always classify each issue as Samsara-side or Client-side.\n"
    "- Samsara-side = slow API responses from *.samsara.com, high TTFB (wait), "
    "server errors, oversized GraphQL payloads. These need internal escalation.\n"
    "- Client-side = high DNS/SSL/connect times, network latency, browser limits, "
    "VPN/proxy overhead. These need customer-side troubleshooting.\n"
    "- Reference exact URLs and ms values from the data. No vague statements.\n"
    "- Focus on the TOP issues only. Skip anything under 1 second unless it errors.\n"
    "- End with concrete next steps the agent can act on immediately. The next "
    "steps MUST correspond to the verdict: a Samsara-side verdict gets ONLY "
    "Samsara-side actions, a Client-side verdict gets ONLY client-side actions. "
    "Include both ONLY when the verdict is explicitly Mixed.\n"
    "- Use markdown with headers, tables, and bold for key values."
)

# NOTE: Gemini models are temporarily hidden from the UI (hidden=True) while we
# standardize on OpenAI. They remain defined here so they can be re-enabled
# quickly by removing the "hidden" flag. Validation still accepts them.
AVAILABLE_MODELS = {
    "gpt-4o-mini":      {"provider": "openai", "label": "GPT-4o Mini (Recommended \u2014 Fast & Cost-effective)"},
    "gpt-4o":           {"provider": "openai", "label": "GPT-4o (Most Thorough)"},
    "gemini-2.5-flash": {"provider": "gemini", "label": "Gemini 2.5 Flash", "hidden": True},
    "gemini-2.5-pro":   {"provider": "gemini", "label": "Gemini 2.5 Pro (Most Capable)", "hidden": True},
}


def visible_models():
    """Return only the models that should be shown in the UI."""
    return {k: v for k, v in AVAILABLE_MODELS.items() if not v.get("hidden")}


DEFAULT_MODEL = "gpt-4o-mini"

# Model used to automatically retry an analysis when the originally selected
# provider (e.g. Gemini) fails. OpenAI is the most reliable fallback today.
FALLBACK_OPENAI_MODEL = "gpt-4o"

DEFAULT_PROMPT = (
    "Analyze the HAR data below and produce a concise, actionable report. "
    "Follow this exact structure:\n\n"
    "## 1. Verdict\n"
    "State the single biggest cause of slowness in ONE sentence. Classify it as:\n"
    "- **Samsara-side** (our API/GraphQL response times, backend processing, "
    "server errors, or large response payloads from *.samsara.com domains)\n"
    "- **Client-side** (customer's network latency, DNS/SSL overhead, browser "
    "resource limits, VPN/proxy interference, or ISP issues)\n"
    "- **Mixed** (both contributing significantly)\n\n"
    "## 2. Primary Bottleneck\n"
    "Identify the single worst offender: the specific request or pattern causing "
    "the most impact. Include the URL, how long it took, and WHY it was slow "
    "(reference the timing breakdown: DNS, Connect, SSL, Wait/TTFB, Receive).\n\n"
    "## 3. Supporting Evidence (Top 3-5 issues only)\n"
    "List only the most impactful additional findings. For each:\n"
    "- The request URL and timing\n"
    "- Whether it is Samsara-side or Client-side\n"
    "- Why it matters\n"
    "Skip minor issues. Do NOT list every slow request.\n\n"
    "## 4. Next Steps & Resolution\n"
    "Give next steps that MATCH THE VERDICT from section 1. Do NOT provide both "
    "sets of actions — pick the side that the verdict identified:\n"
    "- If the verdict is **Samsara-side**: provide ONLY Samsara-side actions "
    "(what to escalate, which team/component, what data to include in the "
    "escalation, and any known workarounds). Do NOT include customer/client-side "
    "troubleshooting steps.\n"
    "- If the verdict is **Client-side**: provide ONLY client-side actions "
    "(e.g., disable VPN, clear cache, try incognito, test on a different network, "
    "check browser version) and what to verify before escalating. Do NOT include "
    "Samsara escalation steps.\n"
    "- ONLY IF the verdict is explicitly **Mixed**: provide both, clearly "
    "separated, and lead with the dominant contributor.\n\n"
    "## 5. Quick Summary Table\n"
    "| Category | Status | Detail |\n"
    "|----------|--------|--------|\n"
    "| Samsara API/Backend | OK/SLOW/ERROR | 1-line summary |\n"
    "| GraphQL Queries | OK/SLOW | 1-line summary |\n"
    "| Network (DNS/SSL/Connect) | OK/SLOW | 1-line summary |\n"
    "| Response Sizes | OK/LARGE | 1-line summary |\n"
    "| Errors (4xx/5xx) | NONE/FOUND | 1-line summary |\n"
    "| WebSocket | OK/ISSUE/N/A | 1-line summary |\n\n"
    "Keep the entire response under 800 words. Be direct and specific. "
    "Reference exact URLs and millisecond values from the data."
)


# Role-based responsibilities for the "Next Steps & Resolution" section, keyed by
# the agent's support level. Surfaced both in the AI prompt and as a deterministic
# banner on the results page.
LEVEL_DISPLAY = {"L1": "L1", "L2": "L2", "L3": "L3 (PSE)"}

AGENT_LEVEL_GUIDANCE = {
    "L1": "Collect all the required information from the customer (reproduction steps, "
          "affected users/pages, timestamps, and a fresh HAR file), then escalate to L2.",
    "L2": "Analyze the provided information together with this HAR log analysis, confirm "
          "the findings, and send it to L3 (PSE) for review.",
    "L3": "As PSE: verify all the troubleshooting steps and logs before escalating to "
          "Engineering. Link the ticket to an existing Jira or create a new one with this "
          "analysis attached.",
}


def normalize_level(level: str) -> Optional[str]:
    """Map a raw support_level string (e.g. 'L1', 'Tier 2', 'PSE') to an
    L1/L2/L3 key, or None when it can't be determined."""
    if not level:
        return None
    l = str(level).upper()
    if "L3" in l or "PSE" in l or "PRODUCT SUPPORT ENGINEER" in l:
        return "L3"
    if "L2" in l or "TIER 2" in l or "T2" in l:
        return "L2"
    if "L1" in l or "TIER 1" in l or "T1" in l:
        return "L1"
    return None


def agent_level_guidance(level: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (display_label, guidance_text) for a raw level, or (None, None)."""
    key = normalize_level(level)
    if not key:
        return None, None
    return LEVEL_DISPLAY[key], AGENT_LEVEL_GUIDANCE[key]


class DashboardPerformanceAnalyzer:
    """Analyzes HAR files for dashboard performance issues using AI."""

    def __init__(self, ticket_number: str, org_id: str, har_file,
                 ai_model: str, user_email: str, custom_prompt: str = "",
                 issue_description: str = "", agent_level: str = ""):
        self.ticket_number = str(ticket_number).strip()
        self.org_id = str(org_id).strip()
        self.har_file = har_file
        self.ai_model = ai_model.strip() if ai_model else DEFAULT_MODEL
        self.user_email = str(user_email)
        self.custom_prompt = custom_prompt.strip() if custom_prompt else DEFAULT_PROMPT
        self.issue_description = issue_description.strip() if issue_description else ""

        # The running agent's support level (L1 / L2 / L3 (PSE)), used to tailor
        # the "Next Steps & Resolution" section to their responsibilities. When the
        # level can't be determined we default to L1 but flag it so the agent knows.
        self.agent_level = (agent_level or "").strip()
        display, guidance = agent_level_guidance(self.agent_level)
        if display is None:
            self.agent_level_unknown = True
            self.agent_level_display = LEVEL_DISPLAY["L1"]
            self.agent_level_guidance = AGENT_LEVEL_GUIDANCE["L1"]
        else:
            self.agent_level_unknown = False
            self.agent_level_display = display
            self.agent_level_guidance = guidance

        if self.ai_model not in AVAILABLE_MODELS:
            logger.warning(f"Invalid model '{self.ai_model}', defaulting to '{DEFAULT_MODEL}'")
            self.ai_model = DEFAULT_MODEL

        self.model_info = AVAILABLE_MODELS[self.ai_model]
        self.model_provider = self.model_info["provider"]

        self.har_data = None
        self.har_summary = None
        self.analysis_result = None

    def _validate_inputs(self) -> Tuple[bool, Optional[str]]:
        ticket_pattern = r'^[0-9]{7}$'
        if not re.match(ticket_pattern, self.ticket_number):
            return False, "Invalid ticket number. Please enter a 7-digit Zendesk ticket number."

        if not self.org_id or not self.org_id.isdigit():
            return False, "Invalid Org ID. Please enter a numeric organization ID."

        if not self.har_file:
            return False, "No HAR file provided. Please upload a HAR file."

        return True, None

    def _parse_har_file(self) -> Tuple[bool, Optional[str]]:
        """Parse uploaded .har or .zip (containing a HAR) into self.har_data."""
        try:
            filename = ""
            if hasattr(self.har_file, "filename"):
                filename = getattr(self.har_file, "filename", "") or ""
            elif hasattr(self.har_file, "name"):
                filename = getattr(self.har_file, "name", "") or ""

            # Prefer binary read so ZIP bytes are not corrupted.
            if hasattr(self.har_file, "read"):
                raw = self.har_file.read()
                if hasattr(self.har_file, "seek"):
                    try:
                        self.har_file.seek(0)
                    except Exception:
                        pass
            else:
                raw = self.har_file

            upload_bytes = (
                len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw or b"")
            )
            upload_mb = upload_bytes / (1024 * 1024)
            if upload_mb > MAX_HAR_SIZE_MB:
                return False, (
                    f"Upload too large ({upload_mb:.1f} MB). "
                    f"Maximum is {MAX_HAR_SIZE_MB} MB."
                )

            text, source_member, extract_error = extract_har_text(raw, filename)
            if extract_error:
                return False, extract_error

            size_mb = len(text.encode("utf-8")) / (1024 * 1024)
            if size_mb > MAX_HAR_SIZE_MB:
                return False, (
                    f"HAR file too large ({size_mb:.1f} MB). "
                    f"Maximum is {MAX_HAR_SIZE_MB} MB."
                )

            self.har_data = json.loads(text)
            if source_member:
                self.har_data.setdefault("_supporttools", {})
                if isinstance(self.har_data["_supporttools"], dict):
                    self.har_data["_supporttools"]["zip_har_member"] = source_member
                    logger.info(
                        f"[DashPerf] Extracted HAR from ZIP member: {source_member}"
                    )

            if "log" not in self.har_data:
                return False, "Invalid HAR file format: missing 'log' key."
            if "entries" not in self.har_data["log"]:
                return False, "Invalid HAR file format: missing 'entries' in log."

            return True, None

        except json.JSONDecodeError as e:
            return False, f"Invalid HAR file: could not parse JSON. Error: {str(e)}"
        except UnicodeDecodeError:
            return False, "Invalid HAR file: could not decode as UTF-8 text."
        except Exception as e:
            return False, f"Error reading HAR file: {str(e)}"

    def _build_summary(self) -> dict:
        """Build a structured summary of the HAR file for AI analysis.

        Extracts timing breakdowns, error requests, GraphQL details,
        and WebSocket info while staying within token limits.
        """
        log = self.har_data['log']
        entries = log.get('entries', [])
        pages = log.get('pages', [])

        summary = {
            "file_info": {
                "har_version": log.get('version', 'unknown'),
                "creator": log.get('creator', {}).get('name', 'unknown'),
                "total_entries": len(entries),
                "total_pages": len(pages),
                "org_id": self.org_id,
            },
            "page_timings": [],
            "overall_stats": {},
            "slowest_requests": [],
            "error_requests": [],
            "graphql_requests": [],
            "websocket_connections": [],
            "timing_distribution": {
                "dns": [], "connect": [], "ssl": [],
                "send": [], "wait": [], "receive": [],
            },
            "domain_breakdown": {},
        }

        for page in pages:
            pt = page.get('pageTimings', {})
            summary["page_timings"].append({
                "id": page.get('id', ''),
                "title": page.get('title', ''),
                "onContentLoad": pt.get('onContentLoad', -1),
                "onLoad": pt.get('onLoad', -1),
            })

        total_time = 0
        total_size_received = 0
        total_size_sent = 0
        status_counts = {}
        method_counts = {}

        enriched_entries = []

        for entry in entries:
            req = entry.get('request', {})
            resp = entry.get('response', {})
            timings = entry.get('timings', {})

            url = req.get('url', '')
            method = req.get('method', 'GET')
            status = resp.get('status', 0)
            entry_time = entry.get('time', 0)
            if entry_time is None:
                entry_time = 0

            parsed = urlparse(url)
            domain = parsed.netloc
            path = parsed.path

            resp_size = resp.get('content', {}).get('size', 0) or 0
            resp_body_size = resp.get('bodySize', 0) or 0
            req_body_size = req.get('bodySize', 0) or 0

            content_type = resp.get('content', {}).get('mimeType', 'unknown')
            if ';' in content_type:
                content_type = content_type.split(';')[0].strip()

            is_graphql = 'graphql' in url.lower() or 'gql' in url.lower()
            is_websocket = url.lower().startswith('wss://') or url.lower().startswith('ws://')

            dns_time = max(0, timings.get('dns', 0) or 0)
            connect_time = max(0, timings.get('connect', 0) or 0)
            ssl_time = max(0, timings.get('ssl', 0) or 0)
            send_time = max(0, timings.get('send', 0) or 0)
            wait_time = max(0, timings.get('wait', 0) or 0)
            receive_time = max(0, timings.get('receive', 0) or 0)

            enriched = {
                "url": url[:300],
                "short_url": f"{domain}{path[:80]}",
                "method": method,
                "status": status,
                "time_ms": round(entry_time, 1),
                "response_size_bytes": resp_size,
                "content_type": content_type,
                "is_graphql": is_graphql,
                "is_websocket": is_websocket,
                "timings": {
                    "dns": round(dns_time, 1),
                    "connect": round(connect_time, 1),
                    "ssl": round(ssl_time, 1),
                    "send": round(send_time, 1),
                    "wait_ttfb": round(wait_time, 1),
                    "receive": round(receive_time, 1),
                },
                "started": entry.get('startedDateTime', ''),
            }

            if is_graphql:
                gql_query_name = self._extract_graphql_name(req, url)
                enriched["graphql_query"] = gql_query_name

            enriched_entries.append(enriched)

            total_time += entry_time
            total_size_received += resp_size
            total_size_sent += req_body_size
            status_counts[status] = status_counts.get(status, 0) + 1
            method_counts[method] = method_counts.get(method, 0) + 1

            summary["timing_distribution"]["dns"].append(dns_time)
            summary["timing_distribution"]["connect"].append(connect_time)
            summary["timing_distribution"]["ssl"].append(ssl_time)
            summary["timing_distribution"]["send"].append(send_time)
            summary["timing_distribution"]["wait"].append(wait_time)
            summary["timing_distribution"]["receive"].append(receive_time)

            if domain not in summary["domain_breakdown"]:
                summary["domain_breakdown"][domain] = {"count": 0, "total_time_ms": 0, "total_size": 0}
            summary["domain_breakdown"][domain]["count"] += 1
            summary["domain_breakdown"][domain]["total_time_ms"] += entry_time
            summary["domain_breakdown"][domain]["total_size"] += resp_size

        summary["overall_stats"] = {
            "total_requests": len(entries),
            "total_time_ms": round(total_time, 1),
            "total_received_bytes": total_size_received,
            "total_received_mb": round(total_size_received / (1024 * 1024), 2),
            "total_sent_bytes": total_size_sent,
            "status_code_counts": status_counts,
            "method_counts": method_counts,
        }

        sorted_by_time = sorted(enriched_entries, key=lambda x: x['time_ms'], reverse=True)
        summary["slowest_requests"] = sorted_by_time[:10]

        summary["error_requests"] = [
            e for e in enriched_entries
            if e["status"] >= 400
        ][:10]

        slow_gql = sorted(
            [e for e in enriched_entries if e["is_graphql"] and e["time_ms"] >= 1000],
            key=lambda x: x['time_ms'], reverse=True
        )[:10]
        summary["graphql_requests"] = slow_gql

        summary["websocket_connections"] = [
            e for e in enriched_entries if e["is_websocket"]
        ]

        for phase in summary["timing_distribution"]:
            vals = summary["timing_distribution"][phase]
            if vals:
                summary["timing_distribution"][phase] = {
                    "avg_ms": round(sum(vals) / len(vals), 1),
                    "max_ms": round(max(vals), 1),
                    "total_ms": round(sum(vals), 1),
                }
            else:
                summary["timing_distribution"][phase] = {"avg_ms": 0, "max_ms": 0, "total_ms": 0}

        self.har_summary = summary
        return summary

    @staticmethod
    def _started_epoch_ms(started: str) -> int:
        """Parse a HAR startedDateTime (ISO-8601) into epoch milliseconds.
        Returns 0 if it can't be parsed (the viewer falls back to entry order)."""
        if not started:
            return 0
        try:
            s = started.strip()
            if s.endswith('Z'):
                s = s[:-1] + '+00:00'
            return int(datetime.fromisoformat(s).timestamp() * 1000)
        except Exception:
            return 0

    def build_browser_view(self) -> dict:
        """Build a Google-HAR-Analyzer-style view of the HAR file: the full list
        of requests with per-phase timings, sizes, status, and analysis flags,
        grouped by page. Rendered as an interactive waterfall on the results page
        (no AI involved)."""
        log = self.har_data['log']
        entries = log.get('entries', [])
        pages = log.get('pages', [])

        page_list = [{
            "id": p.get('id', ''),
            "title": p.get('title', '') or p.get('id', ''),
            "started": p.get('startedDateTime', ''),
        } for p in pages]

        def _phase(timings, name):
            v = timings.get(name, -1)
            if v is None:
                return 0.0
            return v if v > 0 else 0.0

        def _clip(s, n):
            if s is None:
                return ''
            s = str(s)
            return s if len(s) <= n else s[:n] + '\u2026 [truncated]'

        def _headers(hlist):
            out = []
            for h in (hlist or [])[:80]:
                out.append({
                    "name": str(h.get('name', ''))[:200],
                    "value": _clip(h.get('value', ''), 400),
                })
            return out

        def _query(qlist):
            out = []
            for q in (qlist or [])[:80]:
                out.append({
                    "name": str(q.get('name', ''))[:200],
                    "value": _clip(q.get('value', ''), 400),
                })
            return out

        def _cookies(clist):
            out = []
            for c in (clist or [])[:80]:
                out.append({
                    "name": str(c.get('name', ''))[:200],
                    "value": _clip(c.get('value', ''), 400),
                })
            return out

        out_entries = []
        truncated = False
        uploaded = 0
        downloaded = 0

        for idx, entry in enumerate(entries):
            if idx >= MAX_BROWSER_ENTRIES:
                truncated = True
                break

            req = entry.get('request', {}) or {}
            resp = entry.get('response', {}) or {}
            timings = entry.get('timings', {}) or {}

            url = req.get('url', '') or ''
            parsed = urlparse(url)
            status = resp.get('status', 0) or 0
            method = req.get('method', 'GET') or 'GET'
            entry_time = entry.get('time', 0) or 0

            req_size = max(0, req.get('headersSize', 0) or 0) + max(0, req.get('bodySize', 0) or 0)
            content = resp.get('content', {}) or {}
            resp_body_size = resp.get('bodySize', 0) or 0
            content_size = content.get('size', 0) or 0
            resp_size = resp_body_size if resp_body_size and resp_body_size > 0 else content_size

            mime = content.get('mimeType', '') or ''
            if ';' in mime:
                mime = mime.split(';')[0].strip()

            from_cache = (
                bool(entry.get('_fromCache'))
                or status == 304
                or (status == 200 and (resp_body_size is not None and resp_body_size <= 0) and content_size > 0)
            )

            flags = []
            if status == 0:
                flags.append('failed')
            elif status >= 500:
                flags.append('server-error')
            elif status >= 400:
                flags.append('client-error')
            elif 300 <= status < 400:
                flags.append('redirect')
            if from_cache:
                flags.append('cache')
            if url.lower().startswith('https') or url.lower().startswith('wss'):
                flags.append('secure')
            if entry_time >= 1000:
                flags.append('slow')
            if resp_size >= 1024 * 1024:
                flags.append('large')
            if 'graphql' in url.lower() or 'gql' in url.lower():
                flags.append('graphql')
            if url.lower().startswith('ws://') or url.lower().startswith('wss://'):
                flags.append('websocket')

            uploaded += req_size
            downloaded += resp_size

            post_data = req.get('postData', {}) or {}
            req_body = post_data.get('text', '') or ''
            req_body_mime = post_data.get('mimeType', '') or ''

            resp_text = content.get('text', '') or ''
            resp_encoding = content.get('encoding', '') or ''

            detail = {
                "statusText": _clip(resp.get('statusText', ''), 120),
                "httpVersion": _clip(resp.get('httpVersion', '') or req.get('httpVersion', ''), 40),
                "serverIP": _clip(entry.get('serverIPAddress', ''), 60),
                "connectionId": _clip(entry.get('connection', ''), 40),
                "respMime": mime,
                "reqHeaders": _headers(req.get('headers')),
                "respHeaders": _headers(resp.get('headers')),
                "query": _query(req.get('queryString')),
                "reqBodyMime": req_body_mime,
                "reqBody": _clip(req_body, 4000),
                "respEncoding": resp_encoding,
                "respBody": _clip(resp_text, 4000),
                "redirectURL": _clip(resp.get('redirectURL', ''), 500),
                "reqCookies": _cookies(req.get('cookies')),
                "respCookies": _cookies(resp.get('cookies')),
                "fromCache": bool(from_cache),
            }

            out_entries.append({
                "i": idx,
                "started": entry.get('startedDateTime', '') or '',
                "t": self._started_epoch_ms(entry.get('startedDateTime', '') or ''),
                "time": round(entry_time, 1),
                "status": status,
                "method": method,
                "url": url[:500],
                "domain": parsed.netloc,
                "page": entry.get('pageref', '') or '',
                "mime": mime,
                "reqSize": req_size,
                "respSize": resp_size,
                "tim": {
                    "blocked": round(_phase(timings, 'blocked'), 1),
                    "dns": round(_phase(timings, 'dns'), 1),
                    "connect": round(_phase(timings, 'connect'), 1),
                    "ssl": round(_phase(timings, 'ssl'), 1),
                    "send": round(_phase(timings, 'send'), 1),
                    "wait": round(_phase(timings, 'wait'), 1),
                    "receive": round(_phase(timings, 'receive'), 1),
                },
                "flags": flags,
                "detail": detail,
            })

        return {
            "file_info": {
                "har_version": log.get('version', 'unknown'),
                "creator": (log.get('creator', {}) or {}).get('name', 'unknown'),
                "total_entries": len(entries),
                "org_id": self.org_id,
            },
            "pages": page_list,
            "entries": out_entries,
            "truncated": truncated,
            "max_entries": MAX_BROWSER_ENTRIES,
            "overall": {
                "requests": len(out_entries),
                "uploaded_bytes": uploaded,
                "downloaded_bytes": downloaded,
            },
        }

    def analyze_browser(self) -> Tuple[Optional[dict], Optional[str]]:
        """Browser-issues pipeline: validate -> parse -> build waterfall view.
        Does NOT call any AI model."""
        is_valid, error = self._validate_inputs()
        if not is_valid:
            return None, error

        success, error = self._parse_har_file()
        if not success:
            return None, error

        logger.info(f"[DashPerf] Building browser (HAR viewer) view for ticket {self.ticket_number}")
        try:
            view = self.build_browser_view()
        except Exception as e:
            logger.exception(f"[DashPerf] Failed building browser view: {e}")
            return None, f"Failed to build HAR viewer: {str(e)}"
        return view, None

    def analyze_client_error(self) -> Tuple[Optional[dict], Optional[str]]:
        """Client-error pipeline: validate -> parse -> failure inventory -> AI report."""
        is_valid, error = self._validate_inputs()
        if not is_valid:
            return None, error

        success, error = self._parse_har_file()
        if not success:
            return None, error

        logger.info(
            f"[DashPerf] Building client-error inventory for ticket {self.ticket_number}"
        )
        inventory = build_failure_inventory(self.har_data)
        # Keep existing summary shape for results UI helpers.
        self._build_summary()
        self.har_summary["client_error_inventory"] = inventory
        zip_member = (self.har_data.get("_supporttools") or {}).get("zip_har_member")
        if zip_member:
            self.har_summary.setdefault("file_info", {})
            self.har_summary["file_info"]["zip_har_member"] = zip_member

        # Compact prompt: send only what the model needs (faster on large HARs).
        prompt_inventory = {
            "creator": inventory.get("creator"),
            "browser": inventory.get("browser"),
            "pageCount": inventory.get("pageCount"),
            "entryCount": inventory.get("entryCount"),
            "pages": inventory.get("pages"),
            "captureWindow": inventory.get("captureWindow"),
            "failureCount": inventory.get("failureCount"),
            "slowRequestCount": inventory.get("slowRequestCount"),
            "failures": inventory.get("failures"),
            "slowRequests": inventory.get("slowRequests"),
            "failuresTruncated": inventory.get("failuresTruncated"),
            "notes": inventory.get("notes"),
            "zipHarMember": zip_member,
        }
        inventory_json = json.dumps(
            prompt_inventory, separators=(",", ":"), default=str
        )
        if len(inventory_json) > MAX_CLIENT_ERROR_PROMPT_CHARS:
            inventory_json = (
                inventory_json[:MAX_CLIENT_ERROR_PROMPT_CHARS] + "...[truncated]"
            )

        issue_section = ""
        if self.issue_description:
            issue_section = (
                f"\n**Customer Reported Issue:** {self.issue_description}\n"
            )

        level_section = ""
        if self.agent_level_display and self.agent_level_guidance:
            level_note = ""
            if self.agent_level_unknown:
                level_note = (
                    " (support level could not be determined from the profile; "
                    "assume L1.)"
                )
            level_section = (
                f"\n**Support agent running this analysis:** "
                f"{self.agent_level_display}{level_note}\n"
                f"**Agent-level guidance:** {self.agent_level_guidance}\n"
                f"Tailor **What L1 should do next** to this agent's level "
                f"(L1 = collect + escalate; L2 = confirm + package for PSE; "
                f"L3/PSE = verify + Jira).\n"
            )

        prompt = (
            f"{CLIENT_ERROR_DEFAULT_PROMPT}\n\n"
            f"---\n"
            f"**Organization ID:** {self.org_id}\n"
            f"**Ticket Number:** {self.ticket_number}\n"
            f"{issue_section}"
            f"{level_section}\n"
            f"## Structured HAR Failure / Slowness Inventory\n\n"
            f"```json\n{inventory_json}\n```"
        )
        logger.info(
            f"[DashPerf] Client-error prompt size: {len(prompt)} chars, "
            f"provider: {self.model_provider}, failures: {inventory.get('failureCount')}, "
            f"entries: {inventory.get('entryCount')}"
        )

        if self.model_provider == "openai":
            result, error = self._call_openai(prompt, CLIENT_ERROR_SYSTEM_PROMPT)
        elif self.model_provider == "gemini":
            result, error = self._call_gemini(prompt, CLIENT_ERROR_SYSTEM_PROMPT)
            if error and my_config.chat_gpt_api_key:
                logger.warning(
                    f"[DashPerf] Gemini failed ({error}); falling back to "
                    f"OpenAI model '{FALLBACK_OPENAI_MODEL}' for client_error"
                )
                requested_model = self.ai_model
                gemini_error = error
                self.ai_model = FALLBACK_OPENAI_MODEL
                self.model_provider = "openai"
                result, error = self._call_openai(prompt, CLIENT_ERROR_SYSTEM_PROMPT)
                if error:
                    return None, (
                        f"Gemini failed ({gemini_error}) and the OpenAI fallback also "
                        f"failed ({error})."
                    )
                if result:
                    result["fallback_used"] = True
                    result["requested_model"] = requested_model
        else:
            return None, f"Unknown model provider: {self.model_provider}"

        if error:
            return None, error

        self.analysis_result = result
        return result, None

    @staticmethod
    def _inventory_row_is_noise(failure: dict) -> bool:
        """Heuristic for collapsing likely-noise inventory rows in the results UI."""
        if failure.get("likelyNoise") is True:
            return True
        if (failure.get("severityHint") or "").lower() == "noise":
            return True
        notes = " ".join(failure.get("notes") or []).lower()
        markers = (
            "noise",
            "non-fatal",
            "telemetry throttling",
            "advertising",
            "analytics",
            "upsell widget",
            "admin capability",
            "maintenance/upsell",
        )
        return any(m in notes for m in markers)

    def _extract_graphql_name(self, req: dict, url: str) -> str:
        """Try to extract the GraphQL operation name from the request."""
        try:
            if 'postData' in req:
                post_text = req['postData'].get('text', '')
                if post_text:
                    try:
                        body = json.loads(post_text)
                        if isinstance(body, dict):
                            return body.get('operationName', 'unknown')
                        if isinstance(body, list) and body:
                            return body[0].get('operationName', 'unknown')
                    except (json.JSONDecodeError, KeyError):
                        pass

            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            if 'query' in qs:
                q_param = qs['query'][0]
                try:
                    decoded = base64.b64decode(q_param).decode('utf-8', errors='ignore')
                    match = re.search(r'(?:query|mutation|subscription)\s+(\w+)', decoded)
                    if match:
                        return match.group(1)
                except Exception:
                    pass

            if 'q' in qs:
                return qs['q'][0][:60]

        except Exception:
            pass
        return "unknown"

    def _format_prompt(self) -> str:
        """Combine user prompt with the HAR summary data."""
        summary_json = json.dumps(self.har_summary, indent=2, default=str)

        if len(summary_json) > MAX_SUMMARY_CHARS:
            summary_json = summary_json[:MAX_SUMMARY_CHARS] + "\n... [truncated for token limits]"

        issue_section = ""
        if self.issue_description:
            issue_section = (
                f"\n**Customer Reported Issue:** {self.issue_description}\n\n"
                f"CRITICAL INSTRUCTION: The customer has described a specific problem above. "
                f"Your analysis MUST directly address what is causing THAT specific issue. "
                f"In your Verdict (section 1), explicitly connect the root cause you found "
                f"to the customer's complaint. In Next Steps (section 4), tailor the "
                f"recommendations to resolve THIS specific problem. Do not give a generic "
                f"analysis — make it about their issue.\n"
            )

        role_section = ""
        if self.agent_level_display and self.agent_level_guidance:
            level_note = ""
            if self.agent_level_unknown:
                level_note = (
                    " (NOTE: this agent's support level could not be determined, so "
                    "assume L1.)"
                )
            role_section = (
                f"\n**Support agent running this analysis:** {self.agent_level_display}{level_note}\n\n"
                f"ROLE-BASED INSTRUCTION: In the 'Next Steps & Resolution' section (section 4), "
                f"add a clearly labeled subsection titled "
                f"'Your Next Steps as {self.agent_level_display}' that tells THIS agent exactly "
                f"what to do next given their level. Their responsibility at this level is: "
                f"\"{self.agent_level_guidance}\" Make the next steps concrete and specific to "
                f"this HAR analysis, not generic.\n"
            )

        full_prompt = (
            f"{self.custom_prompt}\n\n"
            f"---\n"
            f"**Organization ID:** {self.org_id}\n"
            f"**Ticket Number:** {self.ticket_number}\n"
            f"{issue_section}"
            f"{role_section}\n"
            f"## HAR File Analysis Data\n\n"
            f"```json\n{summary_json}\n```"
        )
        return full_prompt

    def _call_openai(
        self, prompt: str, system_prompt: str = SYSTEM_PROMPT
    ) -> Tuple[Optional[dict], Optional[str]]:
        """Send analysis request to OpenAI."""
        api_key = my_config.chat_gpt_api_key
        if not api_key:
            return None, "Missing OpenAI API key."

        verify_ssl = os.getenv("SSL_CERT_FILE") or True

        http_client = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=180.0, write=60.0, pool=10.0),
            verify=verify_ssl
        )
        client = OpenAI(api_key=api_key, http_client=http_client, max_retries=2)

        max_retries = 3
        base_delay = 2

        for attempt in range(max_retries):
            try:
                logger.info(f"[DashPerf] OpenAI attempt {attempt + 1}/{max_retries}, model: {self.ai_model}")
                start = time.time()

                response = client.chat.completions.create(
                    model=self.ai_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ]
                )

                duration = time.time() - start
                content = response.choices[0].message.content if response.choices else None

                result = {
                    'success': True,
                    'response': content,
                    'model': self.ai_model,
                    'provider': 'openai',
                    'usage': {
                        'prompt_tokens': response.usage.prompt_tokens if response.usage else None,
                        'completion_tokens': response.usage.completion_tokens if response.usage else None,
                        'total_tokens': response.usage.total_tokens if response.usage else None,
                    },
                    'finish_reason': response.choices[0].finish_reason if response.choices else None,
                    'duration_seconds': round(duration, 2),
                }
                logger.info(f"[DashPerf] OpenAI response received in {duration:.2f}s, tokens: {result['usage'].get('total_tokens', 'N/A')}")
                return result, None

            except (APIConnectionError, APITimeoutError) as e:
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"[DashPerf] OpenAI {type(e).__name__} attempt {attempt + 1}, retry in {delay}s")
                    time.sleep(delay)
                    continue
                return None, f"OpenAI connection error after {max_retries} attempts: {str(e)}"

            except RateLimitError:
                if attempt < max_retries - 1:
                    delay = 10 * (attempt + 1)
                    logger.warning(f"[DashPerf] OpenAI rate limited, retry in {delay}s")
                    time.sleep(delay)
                    continue
                return None, "OpenAI rate limit exceeded. Please try again in a few minutes."

            except APIError as e:
                return None, f"OpenAI API error: {str(e)}"

            except Exception as e:
                return None, f"Unexpected OpenAI error: {str(e)}"

        return None, "Failed to get response from OpenAI after multiple attempts."

    def _call_gemini(
        self, prompt: str, system_prompt: str = SYSTEM_PROMPT
    ) -> Tuple[Optional[dict], Optional[str]]:
        """Send analysis request to Google Gemini."""
        try:
            import google.generativeai as genai
        except ImportError:
            return None, "google-generativeai package not installed."

        if not my_config.gemini_api_key:
            return None, "Missing Gemini API key."

        try:
            genai.configure(api_key=my_config.gemini_api_key)
            model = genai.GenerativeModel(
                self.ai_model,
                system_instruction=system_prompt
            )

            logger.info(f"[DashPerf] Gemini request, model: {self.ai_model}")
            start = time.time()
            response = model.generate_content(prompt)
            duration = time.time() - start

            content = response.text if response else None

            usage_metadata = getattr(response, 'usage_metadata', None)
            result = {
                'success': True,
                'response': content,
                'model': self.ai_model,
                'provider': 'gemini',
                'usage': {
                    'prompt_tokens': getattr(usage_metadata, 'prompt_token_count', None),
                    'completion_tokens': getattr(usage_metadata, 'candidates_token_count', None),
                    'total_tokens': getattr(usage_metadata, 'total_token_count', None),
                },
                'finish_reason': 'stop',
                'duration_seconds': round(duration, 2),
            }
            logger.info(f"[DashPerf] Gemini response received in {duration:.2f}s")
            return result, None

        except Exception as e:
            logger.error(f"[DashPerf] Gemini error: {str(e)}")
            return None, f"Gemini API error: {str(e)}"

    def analyze(self) -> Tuple[Optional[dict], Optional[str]]:
        """Run the full analysis pipeline: validate -> parse -> summarize -> AI analyze."""

        is_valid, error = self._validate_inputs()
        if not is_valid:
            return None, error

        success, error = self._parse_har_file()
        if not success:
            return None, error

        logger.info(f"[DashPerf] Building HAR summary for ticket {self.ticket_number}")
        self._build_summary()

        prompt = self._format_prompt()
        logger.info(f"[DashPerf] Prompt size: {len(prompt)} chars, provider: {self.model_provider}")

        if self.model_provider == "openai":
            result, error = self._call_openai(prompt)
        elif self.model_provider == "gemini":
            result, error = self._call_gemini(prompt)
            # Gemini is currently unreliable (e.g. invalid/expired API key).
            # If it fails for any reason, transparently fall back to OpenAI so
            # the agent still gets an analysis instead of an error page.
            if error and my_config.chat_gpt_api_key:
                logger.warning(
                    f"[DashPerf] Gemini failed ({error}); falling back to "
                    f"OpenAI model '{FALLBACK_OPENAI_MODEL}'"
                )
                requested_model = self.ai_model
                self.ai_model = FALLBACK_OPENAI_MODEL
                self.model_provider = "openai"
                fb_result, fb_error = self._call_openai(prompt)
                if fb_error:
                    return None, (
                        f"Gemini failed ({error}) and the OpenAI fallback also "
                        f"failed ({fb_error})."
                    )
                result, error = fb_result, None
                if result:
                    result['fallback_used'] = True
                    result['requested_model'] = requested_model
        else:
            return None, f"Unknown model provider: {self.model_provider}"

        if error:
            return None, error

        self.analysis_result = result
        return result, None
