"""
Persistent Shift Handover Lookup CLI (Level 2 Black Box).

Loads candidate/black-box/handover.json directly from disk on every run so
facts, debunked claims, workcell changes, and next actions persist across
restarts and fresh engineering/AI sessions.

Usage:
  python candidate/black-box/store.py facts
  python candidate/black-box/store.py debunked
  python candidate/black-box/store.py changes
  python candidate/black-box/store.py files
  python candidate/black-box/store.py next
  python candidate/black-box/store.py search <word>
  python candidate/black-box/store.py summary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HANDOVER_PATH = Path(__file__).resolve().parent / "handover.json"


def load_handover(path: Path = HANDOVER_PATH) -> Dict[str, Any]:
    """Load persisted handover JSON from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Handover store not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def print_facts(data: Dict[str, Any]) -> None:
    print("=== VERIFIED FACTS ===")
    for item in data.get("verified_facts", []):
        print(f"[{item['id']}] ({item['status']}) {item['claim']}")
        print(f"  Record  : {item['record_id']}")
        print(f"  Evidence: {', '.join(item['evidence'])}")


def print_debunked(data: Dict[str, Any]) -> None:
    print("=== DEBUNKED CLAIMS ===")
    for item in data.get("debunked_claims", []):
        print(f"[{item['id']}] ({item['classification']}) {item['claim']}")
        print(f"  Record  : {item['record_id']}")
        print(f"  Why     : {item['why_wrong']}")
        print(f"  Evidence: {', '.join(item['evidence'])}")
    unverified = data.get("unverified_claims", [])
    if unverified:
        print("\n=== UNVERIFIED CLAIMS ===")
        for item in unverified:
            print(f"[{item['id']}] ({item['status']}) {item['claim']}")
            print(f"  Record  : {item['record_id']}")
            print(f"  Reason  : {item['reason']}")


def print_changes(data: Dict[str, Any]) -> None:
    print("=== WORKCELL CHANGES ===")
    for idx, ch in enumerate(data.get("workcell_changes", []), 1):
        print(f"{idx}. {ch['change']}")
        print(f"   Scenarios: {', '.join(ch['scenarios'])} | Evidence: {ch['evidence']}")


def print_files(data: Dict[str, Any]) -> None:
    print("=== IMPORTANT FILES ===")
    for f in data.get("important_files", []):
        print(f"- {f['path']}: {f['role']}")


def print_next(data: Dict[str, Any]) -> None:
    print("=== NEXT ACTIONS ===")
    for idx, step in enumerate(data.get("next_actions", []), 1):
        print(f"{idx}. {step}")


def search_handover(data: Dict[str, Any], query: str) -> int:
    """Case-insensitive search across all persisted handover sections."""
    term = query.strip().lower()
    if not term:
        print("Provide a non-empty search query.")
        return 1

    hits: List[str] = []
    sections = [
        ("verified_facts", data.get("verified_facts", [])),
        ("debunked_claims", data.get("debunked_claims", [])),
        ("unverified_claims", data.get("unverified_claims", [])),
        ("workcell_changes", data.get("workcell_changes", [])),
        ("important_files", data.get("important_files", [])),
    ]
    for section_name, entries in sections:
        for entry in entries:
            blob = json.dumps(entry, ensure_ascii=False).lower()
            if term in blob:
                label = entry.get("id") or entry.get("path") or section_name
                summary = entry.get("claim") or entry.get("change") or entry.get("role") or ""
                hits.append(f"[{section_name}:{label}] {summary}\n  {json.dumps(entry, ensure_ascii=False)}")

    for idx, action in enumerate(data.get("next_actions", []), 1):
        if term in action.lower():
            hits.append(f"[next_actions:#{idx}] {action}")

    print(f"=== SEARCH: '{query}' ({len(hits)} match(es)) ===")
    if not hits:
        print("No matching entries found.")
        return 0
    for h in hits:
        print(h)
    return 0


def print_summary(data: Dict[str, Any]) -> None:
    ac = data.get("active_controller", {})
    print(
        f"Workcell: {data.get('workcell')} | Mode: {ac.get('mode')} | "
        f"Controller: {ac.get('command')}"
    )
    print(
        f"Counts: {len(data.get('verified_facts', []))} verified, "
        f"{len(data.get('debunked_claims', []))} debunked, "
        f"{len(data.get('unverified_claims', []))} unverified, "
        f"{len(data.get('workcell_changes', []))} changes, "
        f"{len(data.get('next_actions', []))} next actions\n"
    )
    print_debunked(data)
    print()
    print_next(data)


def main(argv: List[str]) -> int:
    data = load_handover()
    cmd = argv[0].lower() if argv else "summary"

    if cmd == "facts":
        print_facts(data)
        return 0
    if cmd == "debunked":
        print_debunked(data)
        return 0
    if cmd == "changes":
        print_changes(data)
        return 0
    if cmd == "files":
        print_files(data)
        return 0
    if cmd == "next":
        print_next(data)
        return 0
    if cmd == "summary":
        print_summary(data)
        return 0
    if cmd == "search":
        if len(argv) < 2:
            print("Usage: python candidate/black-box/store.py search <word>")
            return 1
        return search_handover(data, " ".join(argv[1:]))

    print(f"Unknown command: {cmd!r}")
    print("Valid commands: facts | debunked | changes | files | next | search <word> | summary")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
