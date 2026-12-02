"""Accept .har uploads or .zip archives that contain a HAR.

Prior ZIP failures were commonly caused by:
1) the handler rejecting non-.har extensions before parse, and
2) decoding ZIP bytes as UTF-8 before detecting the archive.

This helper detects ZIP by magic bytes first, never UTF-8-decodes ZIP
payloads, ignores macOS junk (__MACOSX), and auto-selects the largest HAR
when a ZIP contains more than one.
"""

from __future__ import annotations

import io
import zipfile
from typing import Optional, Tuple

ZIP_MAGIC = b"PK\x03\x04"
# Keep in sync with DashboardPerformance.MAX_HAR_SIZE_MB
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def _looks_like_zip(data: bytes, filename: str = "") -> bool:
    name = (filename or "").lower().strip()
    if name.endswith(".zip"):
        return True
    return isinstance(data, (bytes, bytearray)) and data.startswith(ZIP_MAGIC)


def _is_junk_member(name: str) -> bool:
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    if any(p.startswith("__MACOSX") for p in parts):
        return True
    base = parts[-1] if parts else normalized
    if base.startswith(".") or base in (".DS_Store", "Thumbs.db"):
        return True
    return False


def _safe_named_har_members(names: list[str]) -> list[str]:
    har_members = []
    for name in names:
        normalized = name.replace("\\", "/")
        if ".." in normalized.split("/"):
            continue
        if _is_junk_member(normalized):
            continue
        if normalized.endswith("/"):
            continue
        if normalized.lower().endswith(".har"):
            har_members.append(normalized)
    return har_members


def _looks_like_har_bytes(data: bytes) -> bool:
    """True when member bytes look like HAR JSON (extension-agnostic)."""
    if not data:
        return False
    sample = data.lstrip()[:4096]
    if sample.startswith(b"\xef\xbb\xbf"):
        sample = sample[3:]
    if not sample.startswith((b"{", b"[")):
        return False
    # Prefer decoding a small prefix; fall back to latin-1 for sniff only.
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        text = sample.decode("latin-1", errors="ignore")
    lower = text.lower()
    return '"log"' in lower and ("entries" in lower or "pages" in lower)


def extract_har_text(
    raw: bytes | str,
    filename: str = "",
) -> Tuple[str, Optional[str], Optional[str]]:
    """Return (har_text, source_member_name, error).

    - Plain .har / JSON text is returned as UTF-8 text.
    - .zip is detected by extension or PK magic bytes.
    - ZIP may contain one or more .har files; if multiple, the largest is used.
    """
    if isinstance(raw, str):
        return raw, None, None

    if not isinstance(raw, (bytes, bytearray)):
        return "", None, "Unsupported upload type."

    data = bytes(raw)
    if len(data) > MAX_UPLOAD_BYTES:
        mb = len(data) / (1024 * 1024)
        return "", None, f"Upload too large ({mb:.1f} MB). Maximum is 100 MB."

    if not _looks_like_zip(data, filename):
        try:
            return data.decode("utf-8"), None, None
        except UnicodeDecodeError:
            return "", None, (
                "Invalid HAR file: could not decode as UTF-8 text. "
                "If this is a ZIP, rename it to .zip and retry."
            )

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            har_members = _safe_named_har_members(names)

            # Chrome/"Save as" ZIPs sometimes omit the .har suffix (e.g. "EMPFO").
            if not har_members:
                candidates = []
                for name in names:
                    normalized = name.replace("\\", "/")
                    if ".." in normalized.split("/") or _is_junk_member(normalized):
                        continue
                    if normalized.endswith("/"):
                        continue
                    lower = normalized.lower()
                    if lower.endswith((".zip", ".tar", ".tgz")) or (
                        lower.endswith(".gz") and not lower.endswith(".har.gz")
                    ):
                        continue
                    info = zf.getinfo(name)
                    if info.file_size > MAX_UPLOAD_BYTES or info.file_size == 0:
                        continue
                    blob = zf.read(name)
                    if _looks_like_har_bytes(blob):
                        candidates.append((info.file_size, normalized, blob))
                if not candidates:
                    preview = (
                        ", ".join(n for n in names[:20] if not _is_junk_member(n))
                        or "(empty)"
                    )
                    return (
                        "",
                        None,
                        "ZIP contains no HAR content (.har or HAR JSON). "
                        f"Members: {preview}",
                    )
                candidates.sort(reverse=True)
                chosen_size, member, extracted = candidates[0]
                note_member = f"{member} (detected HAR JSON, no .har extension)"
                if len(candidates) > 1:
                    note_member = (
                        f"{member} (auto-selected largest of {len(candidates)} "
                        "HAR-like members; no .har extension)"
                    )
            else:
                sized = []
                for member_name in har_members:
                    info = zf.getinfo(member_name)
                    sized.append((info.file_size, member_name))
                sized.sort(reverse=True)
                member = sized[0][1]
                chosen_size = sized[0][0]

                lower = member.lower()
                if lower.endswith((".zip", ".tar", ".tgz")) or (
                    lower.endswith(".gz") and not lower.endswith(".har.gz")
                ):
                    return "", None, "Refusing nested archive member inside ZIP."

                if chosen_size > MAX_UPLOAD_BYTES:
                    return "", None, "HAR inside ZIP is too large (over 100 MB)."

                extracted = zf.read(member)
                note_member = member
                if len(har_members) > 1:
                    note_member = (
                        f"{member} (auto-selected largest of {len(har_members)} HARs)"
                    )
    except zipfile.BadZipFile:
        return "", None, (
            "Invalid ZIP file. Re-zip the .har (normal compression) and retry."
        )
    except Exception as e:
        return "", None, f"Error reading ZIP file: {e}"

    if len(extracted) > MAX_UPLOAD_BYTES:
        return "", None, "HAR inside ZIP is too large (over 100 MB)."

    try:
        return extracted.decode("utf-8"), note_member, None
    except UnicodeDecodeError:
        return "", None, f"HAR inside ZIP could not be decoded as UTF-8 ({member})."
