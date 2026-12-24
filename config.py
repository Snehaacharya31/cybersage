"""Central configuration for CyberSage."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DB_PATH = BASE_DIR / "cybersage.db"
KB_PATH = DATA_DIR / "attack_kb.json"
LABELED_ALERTS_PATH = DATA_DIR / "labeled_alerts.json"
SAMPLE_CSV = DATA_DIR / "sample_flows.csv"
MODEL_PATH = MODEL_DIR / "detector.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# Local LLM (Ollama). Install from https://ollama.com then run: ollama pull llama3.2
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))

# Features used by the built-in synthetic dataset.
# If you train on CIC-IDS2017 / UNSW-NB15, use --auto-features in train_detector.py.
FEATURES = [
    "duration",
    "protocol_id",
    "dst_port",
    "src_bytes",
    "dst_bytes",
    "packets_per_sec",
    "syn_ratio",
    "failed_logins",
    "unique_dst_ports",
    "conn_count_60s",
    "http_error_rate",
    "payload_entropy",
]
LABEL_COL = "label"
PROTOCOLS = {0: "TCP", 1: "UDP", 2: "ICMP"}

# What the ML detector predicts -> default MITRE ATT&CK technique (fallback mapping).
LABEL_TO_TECHNIQUE = {
    "DDoS": "T1498",
    "BruteForce": "T1110",
    "PortScan": "T1046",
    "WebAttack": "T1190",
}

# Words added to the retrieval query so RAG finds the right technique for each label.
LABEL_HINTS = {
    "DDoS": "denial of service flood overwhelm bandwidth high packet rate",
    "BruteForce": "brute force password guessing repeated failed logins credential",
    "PortScan": "port scan network service discovery probing many ports reconnaissance",
    "WebAttack": "exploit public-facing web application injection http errors payload",
}

SEVERITY_BY_LABEL = {
    "DDoS": "High",
    "BruteForce": "High",
    "PortScan": "Medium",
    "WebAttack": "High",
}

# Default severity per ATT&CK technique (used by the offline explainer when the detector gives no label).
SEVERITY_BY_TECHNIQUE = {
    "T1110": "High", "T1498": "High", "T1499": "High", "T1046": "Medium", "T1595": "Low",
    "T1190": "High", "T1566": "High", "T1078": "High", "T1071": "High", "T1048": "Critical",
    "T1021": "High", "T1059": "High", "T1486": "Critical", "T1133": "High",
}
