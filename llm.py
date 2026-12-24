"""LLM layer: explains an alert using a local model (Ollama).

If Ollama is not running, a rule-based explainer is used so the project still works.
`use_rag=False` gives the LLM no ATT&CK context (used for the RAG vs no-RAG experiment).
"""
import json
import re

import requests

import config

TECH_RE = re.compile(r"T\d{4}(?:\.\d{3})?")


def ollama_available():
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=2)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return r.ok and any(config.OLLAMA_MODEL.split(":")[0] in n for n in names)
    except Exception:
        return False


def _build_prompt(alert_text, contexts, label):
    if contexts:
        ctx = "\n".join(
            f"- {c['id']} {c['name']} (tactic: {c['tactic']}): {c['description']} "
            f"Recommended mitigation: {c['mitigation']}"
            for c in contexts
        )
        ctx_block = f"Use ONLY these MITRE ATT&CK techniques as your reference:\n{ctx}\n"
    else:
        ctx_block = "Use your own knowledge of the MITRE ATT&CK framework.\n"
    detector = f"The ML detector classified this event as: {label}.\n" if label else ""
    return (
        "You are a SOC assistant helping non-expert staff understand security alerts.\n"
        f"{ctx_block}\n{detector}"
        f"ALERT:\n{alert_text}\n\n"
        "Reply with JSON only, using exactly these keys:\n"
        '{"summary": "2 simple sentences, no jargon",'
        ' "severity": "Low|Medium|High|Critical",'
        ' "technique_id": "e.g. T1110",'
        ' "technique_name": "name",'
        ' "recommended_actions": ["step 1", "step 2", "step 3"]}'
    )


def _call_ollama(prompt):
    r = requests.post(
        f"{config.OLLAMA_URL}/api/generate",
        json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.1}},
        timeout=config.OLLAMA_TIMEOUT,
    )
    r.raise_for_status()
    return json.loads(r.json()["response"])


def rule_based_explanation(alert_text, contexts, label, confidence=None):
    """Offline fallback: build the explanation from the best retrieved technique."""
    top = contexts[0] if contexts else None
    severity = config.SEVERITY_BY_LABEL.get(label) or config.SEVERITY_BY_TECHNIQUE.get(top["id"] if top else "", "Medium")
    if top is None:
        return {
            "summary": f"The detector flagged this event as {label}. No ATT&CK match was found.",
            "severity": severity,
            "technique_id": config.LABEL_TO_TECHNIQUE.get(label, "Unknown"),
            "technique_name": "Unknown",
            "recommended_actions": ["Review the raw logs", "Escalate to a security analyst"],
        }
    steps = [s.strip()[0].upper() + s.strip()[1:] for s in re.split(r";\s*", top["mitigation"].rstrip(".")) if s.strip()]
    conf = f" (confidence {confidence:.0%})" if confidence is not None else ""
    return {
        "summary": (
            f"This activity looks like '{top['name']}'{conf}. {top['description'].split('. ')[0].rstrip('.')}."
        ),
        "severity": severity,
        "technique_id": top["id"],
        "technique_name": top["name"],
        "recommended_actions": steps[:4],
    }


def explain(alert_text, contexts, label=None, confidence=None, use_llm=True, use_rag=True):
    """Return dict: summary, severity, technique_id, technique_name, recommended_actions, engine."""
    ctx = contexts if use_rag else []
    err = ""
    if use_llm and ollama_available():
        try:
            out = _call_ollama(_build_prompt(alert_text, ctx, label))
            out["engine"] = f"ollama:{config.OLLAMA_MODEL}" + ("+rag" if use_rag else "")
            tid = TECH_RE.search(str(out.get("technique_id", "")))
            out["technique_id"] = tid.group(0) if tid else "Unknown"
            if not isinstance(out.get("recommended_actions"), list):
                out["recommended_actions"] = [str(out.get("recommended_actions", ""))]
            return out
        except Exception as e:  # fall through to the rule-based explainer
            err = f"LLM error: {e}"
    out = rule_based_explanation(alert_text, contexts, label, confidence)
    out["engine"] = "rule-based (Ollama not running)" if use_llm else "rule-based"
    if err:
        out["engine"] += f" [{err[:80]}]"
    return out
