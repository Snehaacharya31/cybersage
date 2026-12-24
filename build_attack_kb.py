"""Optional: build the full MITRE ATT&CK knowledge base from the official STIX file.

1. Download enterprise-attack.json from https://github.com/mitre-attack/attack-stix-data
2. Run: python build_attack_kb.py enterprise-attack.json

This replaces data/attack_kb.json with ~200 techniques. The default file already has
14 hand-written techniques that cover the demo attacks.
"""
import json
import sys

import config


def main(path):
    with open(path, encoding="utf-8") as f:
        objs = json.load(f)["objects"]
    kb = []
    for o in objs:
        if o.get("type") != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        if "." in next((r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), ""):
            continue  # skip sub-techniques to keep the KB small
        ext = next((r for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
        if not ext:
            continue
        tactics = ", ".join(p["phase_name"].replace("-", " ").title() for p in o.get("kill_chain_phases", []))
        kb.append(
            {
                "id": ext["external_id"],
                "name": o["name"],
                "tactic": tactics,
                "description": o.get("description", "").split("\n")[0][:700],
                "keywords": "",
                "detection": (o.get("x_mitre_detection", "") or "")[:300],
                "mitigation": "See https://attack.mitre.org/techniques/" + ext["external_id"],
            }
        )
    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.KB_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2)
    print(f"Wrote {len(kb)} techniques to {config.KB_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
