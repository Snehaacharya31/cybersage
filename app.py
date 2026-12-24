"""CyberSage dashboard (Streamlit).

Run:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

import config
import db
import generate_sample_data
import llm
import train_detector
from pipeline import CyberSage

st.set_page_config(page_title="CyberSage", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_system():
    return CyberSage()


@st.cache_data(ttl=10)
def ollama_status():
    return llm.ollama_available()


st.title("🛡️ CyberSage")
st.caption("Offline AI assistant that detects cyber attacks and explains them in plain language (ML + LLM + RAG on MITRE ATT&CK)")

# ---------- First run: train the detector ----------
if not config.MODEL_PATH.exists():
    st.warning("No trained detector found yet.")
    if st.button("Train detector on sample data"):
        with st.spinner("Training Random Forest..."):
            train_detector.train()
        st.cache_resource.clear()
        st.rerun()
    st.stop()

system = load_system()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    source = st.radio("Traffic source", ["Generate sample traffic", "Upload CSV"])
    if source == "Generate sample traffic":
        n = st.slider("Flows per attack class", 20, 300, 60, 10)
        seed = st.number_input("Random seed", 0, 9999, 7)
        if st.button("Load traffic", type="primary"):
            raw = generate_sample_data.generate(n, int(seed))
            st.session_state["detected"] = system.detect(raw.drop(columns=[config.LABEL_COL]))
            st.session_state["truth"] = raw[config.LABEL_COL]
    else:
        up = st.file_uploader("Flow CSV (same columns as data/sample_flows.csv)", type="csv")
        if up is not None and st.button("Analyze file", type="primary"):
            raw = pd.read_csv(up)
            raw.columns = [c.strip() for c in raw.columns]
            st.session_state["detected"] = system.detect(raw.drop(columns=[config.LABEL_COL], errors="ignore"))
            st.session_state.pop("truth", None)

    st.divider()
    use_rag = st.toggle("Use RAG (MITRE ATT&CK context)", value=True)
    use_llm = st.toggle("Use local LLM (Ollama)", value=True)
    if use_llm:
        if ollama_status():
            st.success(f"Ollama ready: {config.OLLAMA_MODEL}")
        else:
            st.info("Ollama not running, using the offline rule-based explainer.")
    st.caption(f"Retrieval backend: {system.retriever.backend}")

detected = st.session_state.get("detected")
tab_alerts, tab_explain, tab_history, tab_model = st.tabs(["Alerts", "Explain an alert", "History", "Model"])

# ---------- Alerts ----------
with tab_alerts:
    if detected is None:
        st.info("Load traffic from the sidebar to start.")
    else:
        attacks = system.attack_rows(detected)
        c1, c2, c3 = st.columns(3)
        c1.metric("Flows analysed", len(detected))
        c2.metric("Attacks flagged", len(attacks))
        c3.metric("Attack share", f"{len(attacks) / max(len(detected), 1):.1%}")
        st.subheader("Detected activity by type")
        st.bar_chart(detected["predicted_label"].value_counts())
        st.subheader("Flagged alerts")
        show = ["timestamp", "src_ip", "dst_ip", "dst_port", "predicted_label", "confidence"]
        show = [c for c in show if c in attacks.columns]
        st.dataframe(attacks.sort_values("confidence", ascending=False)[show], use_container_width=True)
        if "truth" in st.session_state:
            acc = (detected["predicted_label"].values == st.session_state["truth"].values).mean()
            st.caption(f"Accuracy against the known sample labels: {acc:.1%}")

# ---------- Explain ----------
with tab_explain:
    if detected is None:
        st.info("Load traffic from the sidebar first.")
    else:
        attacks = system.attack_rows(detected).sort_values("confidence", ascending=False)
        if attacks.empty:
            st.success("No attacks flagged.")
        else:
            options = {
                f"#{i}  {r.predicted_label}  |  {r.get('src_ip', '?')}  |  confidence {r.confidence:.0%}": i
                for i, r in attacks.head(200).iterrows()
            }
            choice = st.selectbox("Choose a flagged alert", list(options))
            idx = options[choice]
            row = detected.loc[idx].to_dict()
            st.markdown("**Raw alert**")
            st.code(row["alert_text"], language=None)

            if st.button("Explain this alert", type="primary"):
                with st.spinner("Retrieving ATT&CK context and generating explanation..."):
                    st.session_state["last"] = (idx, system.explain_row(row, use_rag=use_rag, use_llm=use_llm))

            last = st.session_state.get("last")
            if last and last[0] == idx:
                res = last[1]
                sev = str(res.get("severity", "Medium"))
                box = st.error if sev in ("High", "Critical") else st.warning if sev == "Medium" else st.info
                box(f"Severity: {sev}   |   ATT&CK: {res.get('technique_id')} {res.get('technique_name', '')}")
                st.markdown("**What happened**")
                st.write(res.get("summary"))
                st.markdown("**What to do**")
                for step in res.get("recommended_actions", []):
                    st.markdown(f"- {step}")
                with st.expander("Retrieved MITRE ATT&CK context"):
                    st.table(pd.DataFrame(res.get("retrieved", [])))
                st.caption(f"Engine: {res.get('engine')}")
                if st.button("Save to database"):
                    row["alert_text"] = row.get("alert_text")
                    aid = db.save_alert(row, res)
                    st.success(f"Saved as alert #{aid}")

# ---------- History ----------
with tab_history:
    hist = db.load_alerts()
    if hist.empty:
        st.info("No saved alerts yet. Explain an alert and click 'Save to database'.")
    else:
        st.dataframe(hist.drop(columns=["alert_text", "actions"]), use_container_width=True)
        st.subheader("Analyst feedback")
        aid = st.selectbox("Alert id", hist["id"].tolist())
        verdict = st.radio("Was the explanation correct?", ["correct", "incorrect"], horizontal=True)
        if st.button("Submit feedback"):
            db.set_feedback(int(aid), verdict)
            st.success("Feedback saved.")
            st.rerun()

# ---------- Model ----------
with tab_model:
    if config.METRICS_PATH.exists():
        m = json.loads(config.METRICS_PATH.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy']:.3f}")
        c2.metric("Precision", f"{m['precision_weighted']:.3f}")
        c3.metric("Recall", f"{m['recall_weighted']:.3f}")
        c4.metric("F1-score", f"{m['f1_weighted']:.3f}")
        st.subheader("Confusion matrix (rows = true, columns = predicted)")
        st.dataframe(pd.DataFrame(m["confusion_matrix"], index=m["classes"], columns=m["classes"]))
        st.subheader("Per-class results")
        per = pd.DataFrame(m["per_class"]).T.loc[m["classes"], ["precision", "recall", "f1-score", "support"]]
        st.dataframe(per.round(3))
    else:
        st.info("Run train_detector.py to create metrics.")
