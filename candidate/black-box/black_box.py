"""
Persistent Engineering Black Box CLI for ATLAS-6R Cell 04.

Usage:
  python candidate/black-box/black_box.py list
  python candidate/black-box/black_box.py query <keyword>
  python candidate/black-box/black_box.py export
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

STORE_PATH = Path(__file__).resolve().parent / "handover.json"


def load_store() -> Dict[str, Any]:
    with STORE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_entries(store: Dict[str, Any]) -> None:
    print(f"=== {store['workcell']} Black Box (updated {store['updatedAt']}) ===")
    print(f"Verified Facts ({len(store['verifiedFacts'])}):")
    for item in store["verifiedFacts"]:
        print(f"  [{item['id']}] {item['topic']} (citations: {', '.join(item['citations'])})")
    print(f"\nOutdated / False Claims ({len(store['outdatedOrFalseClaims'])}):")
    for item in store["outdatedOrFalseClaims"]:
        print(f"  [{item['id']}] {item['status']}: {item['claim']} (source: {item['source']})")


def query_entries(store: Dict[str, Any], keyword: str) -> List[Dict[str, Any]]:
    needle = keyword.lower()
    matches: List[Dict[str, Any]] = []
    for section in ("verifiedFacts", "outdatedOrFalseClaims"):
        for item in store[section]:
            blob = json.dumps(item).lower()
            if needle in blob:
                matches.append({"section": section, **item})
    print(json.dumps(matches, indent=2))
    return matches


def export_handover(store: Dict[str, Any]) -> None:
    print(json.dumps(store, indent=2))


def main(argv: List[str]) -> int:
    store = load_store()
    cmd = argv[0] if argv else "list"
    if cmd == "list":
        list_entries(store)
        return 0
    if cmd == "query" and len(argv) >= 2:
        query_entries(store, " ".join(argv[1:]))
        return 0
    if cmd == "export":
        export_handover(store)
        return 0
    print("Usage: black_box.py [list | query <keyword> | export]", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
