# CyberSage

An offline web application that detects cyber attacks with machine learning and explains each alert in plain language using a local LLM grounded in MITRE ATT&CK (RAG).

```
network flows -> ML detector -> RAG lookup (MITRE ATT&CK) -> LLM explanation -> Streamlit dashboard + SQLite
```

## Quick start

```bash
pip install -r requirements.txt

python generate_sample_data.py      # creates data/sample_flows.csv (synthetic)
python train_detector.py            # trains Random Forest, saves models/detector.joblib + metrics.json
python evaluate.py                  # retrieval accuracy (+ LLM with/without RAG if Ollama is running)
streamlit run app.py                # dashboard at http://localhost:8501
```

The app works without an LLM (it falls back to a rule-based explainer built from the retrieved ATT&CK technique).

## Enable the local LLM (free, offline)

1. Install Ollama from https://ollama.com
2. `ollama pull llama3.2`
3. Keep Ollama running. CyberSage detects it automatically.

Use another model with `set OLLAMA_MODEL=mistral` (Windows) or `export OLLAMA_MODEL=mistral` (Linux/Mac).

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Paths, features, label-to-technique mapping, Ollama settings |
| `generate_sample_data.py` | Synthetic network flows (Normal, DDoS, BruteForce, PortScan, WebAttack) |
| `train_detector.py` | Trains Random Forest or XGBoost, prints precision/recall/F1 and confusion matrix |
| `data/attack_kb.json` | 14 MITRE ATT&CK techniques used by RAG (mitigation steps are separated by semicolons) |
| `build_attack_kb.py` | Optional: build the full ATT&CK knowledge base from the official STIX file |
| `rag.py` | Retriever (TF-IDF by default, optional sentence-transformers + FAISS) |
| `llm.py` | Ollama call with JSON output, plus offline rule-based fallback |
| `pipeline.py` | Detect -> retrieve -> explain |
| `db.py` | SQLite storage for alerts, explanations and analyst feedback |
| `app.py` | Streamlit dashboard |
| `evaluate.py` | Evaluation for the report (retrieval accuracy, RAG vs no-RAG) |
| `data/labeled_alerts.json` | Hand-labeled alerts with the correct ATT&CK technique |

## Use real datasets (for the final report)

Download CIC-IDS2017 or UNSW-NB15 (CSV) and train with:

```bash
python train_detector.py --data path/to/file.csv --label-col Label --auto-features --smote
```

`--auto-features` uses every numeric column. The sample alert-text builder in `pipeline.py` expects the synthetic feature names, so for real datasets edit `describe_flow()` to describe the columns you care about, and update `LABEL_TO_TECHNIQUE` and `LABEL_HINTS` in `config.py` for the dataset's attack labels.

## Experiments to report

1. Detector: precision, recall, F1, confusion matrix (`models/metrics.json`).
2. ML-only vs ML + LLM: ML-only gives a label; ML + LLM adds explanation, severity, ATT&CK ID and actions.
3. RAG vs no RAG: `python evaluate.py` with Ollama running reports ATT&CK mapping accuracy both ways.
4. Grow `data/labeled_alerts.json` to 50+ alerts for stronger numbers.

## Notes

- The sample data is synthetic, so detector scores are higher than they would be on real traffic. Report results on CIC-IDS2017 or UNSW-NB15 as your main numbers.
- LLM output can be wrong. The dashboard supports analyst feedback (History tab) so you can measure explanation quality.
"# cybersage" 
