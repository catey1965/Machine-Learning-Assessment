import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CyberSecure Analytics", layout="wide")

BASE_DIR = os.getcwd()
DATA_PATH = os.path.join(BASE_DIR, "features_ceas08.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model_results.csv")
PRIVACY_PATH = os.path.join(BASE_DIR, "privacy_results.csv")
SCORED_PATH = os.path.join(BASE_DIR, "scored_test.csv")
MODEL_FILE = os.path.join(BASE_DIR, "phishing_model.joblib")
FIGURES_PATH = os.path.join(BASE_DIR, "figures")

# Check that all files exist
required_files = [DATA_PATH, MODEL_PATH, PRIVACY_PATH, SCORED_PATH, MODEL_FILE]
missing_files = [os.path.basename(p) for p in required_files if not os.path.exists(p)]
if missing_files:
    st.error("Missing file(s): " + ", ".join(missing_files))
    st.stop()


@st.cache_data
def load_tables():
    labels = pd.read_csv(DATA_PATH, usecols=["label"])["label"]
    results = pd.read_csv(MODEL_PATH)
    privacy = pd.read_csv(PRIVACY_PATH)
    scored = pd.read_csv(SCORED_PATH, keep_default_na=False)
    return labels, results, privacy, scored


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_FILE)
    return bundle["vectorizer"], bundle["model"]


labels, model_results, privacy_results, scored = load_tables()
vectorizer, detection_model = load_model()


# Helper functions
def anonymise_email(text):
    url = r"(?:https?://|www\.)\S+"
    email = r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    phone = r"(?<!\d)(?:\+?\d[\d\s().\-]{8,}\d)(?!\d)"
    html = r"<[^>]+>"

    text = re.sub(html, " ", text)
    text = re.sub(email, " EMAILTOKEN ", text)
    text = re.sub(url, " URLTOKEN ", text)
    text = re.sub(phone, " PHONETOKEN ", text)
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def phishing_probability(text):
    cleaned = anonymise_email(text)
    if not cleaned:
        return None, cleaned
    probability = detection_model.predict_proba(vectorizer.transform([cleaned]))[0][1]
    return float(probability), cleaned


def severity(probability, threshold):
    if probability < threshold:
        return "Low"
    if probability >= 0.95:
        return "Critical"
    if probability >= 0.85:
        return "High"
    return "Medium"


def explain(cleaned_text, top_n=5):
    values = vectorizer.transform([cleaned_text]).toarray()[0] * detection_model.coef_[0]
    terms = vectorizer.get_feature_names_out()
    order = np.argsort(values)
    phishing_words = [terms[i] for i in order[::-1][:top_n] if values[i] > 0]
    legitimate_words = [terms[i] for i in order[:top_n] if values[i] < 0]
    return phishing_words, legitimate_words


def alert_kpis(table, threshold):
    is_phishing = table["label"] == 1
    flagged = table["probability"] >= threshold
    alerts = int(flagged.sum())
    true_alerts = int((flagged & is_phishing).sum())
    return {
        "alerts": alerts,
        "true_alerts": true_alerts,
        "false_alarms": int((flagged & ~is_phishing).sum()),
        "missed": int((~flagged & is_phishing).sum()),
        "precision": true_alerts / alerts if alerts else 0.0,
        "recall": true_alerts / int(is_phishing.sum()),
    }


def show_figure(title, filename):
    path = os.path.join(FIGURES_PATH, filename)
    st.subheader(title)
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning("Figure not found: " + filename)


EXAMPLES = {
    "(write your own)": ("", ""),
    "Pharmacy offer": (
        "Special offer today",
        "Buy cheap pills online without prescription. Click http://cheap-pills.example.com "
        "or call +44 20 7946 0958 now and win a bonus gift!"),
    "Account warning": (
        "Your account has been suspended",
        "Dear customer, your account will expire today. Please verify your password "
        "immediately at www.account-check.example.com to avoid closure."),
    "Mailing list reply": (
        "Re: patch for the build script",
        "Thanks for the patch, I tested it on linux and it works. I will send a short "
        "note to the list. Cheers"),
}

# Style
st.markdown("""
<style>
[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 16px;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.25);
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("CyberSecure Analytics Ltd")
st.sidebar.caption("AI-Powered Email Security")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Live Email Detection", "Alert Centre", "Live Simulation",
     "Model Performance", "Privacy", "Clustering"],
)

threshold = st.sidebar.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.divider()
st.sidebar.success("Detection system ready")
st.sidebar.caption("Privacy-aware AI prototype")

# Pages
if page == "Overview":
    st.title("CyberSecure Analytics Ltd")
    st.subheader("AI-Powered Phishing Detection Dashboard")

    total_emails = len(labels)
    phishing = int(labels.sum())
    legitimate = total_emails - phishing
    best_f1 = model_results["f1"].max()
    best_model = model_results.loc[model_results["f1"].idxmax(), "model"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Emails", f"{total_emails:,}")
    c2.metric("Phishing/Spam Emails", f"{phishing:,}")
    c3.metric("Legitimate Emails", f"{legitimate:,}")
    c4.metric("Best F1", f"{best_f1:.2%}")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Email Class Distribution")
        class_counts = pd.DataFrame({"Category": ["Legitimate", "Phishing/Spam"],
                                     "Emails": [legitimate, phishing]})
        st.bar_chart(class_counts.set_index("Category"))
    with col2:
        st.subheader("Best Performing Model")
        st.success("Best model: " + best_model)
        st.write("F1 combines precision and recall.")

    st.divider()
    show_figure("Class Balance", "fig1_class_balance.png")
    show_figure("Feature Distributions", "fig2_distributions.png")
    show_figure("Phishing Share by Hour", "fig3_hour.png")
    show_figure("Feature Correlation", "fig4_correlation.png")

elif page == "Live Email Detection":
    st.title("Live Email Detection")
    st.write("Enter an e-mail or select an example.")

    choice = st.selectbox("Example", list(EXAMPLES.keys()))
    default_subject, default_body = EXAMPLES[choice]
    subject = st.text_input("Subject", value=default_subject, key="subject_" + choice)
    email_body = st.text_area("Text", value=default_body, height=180, key="body_" + choice)

    if st.button("Analyse Email"):
        if not email_body.strip() and not subject.strip():
            st.warning("Please enter an email first.")
        else:
            probability, cleaned = phishing_probability(subject + " " + email_body)
            if probability is None:
                st.warning("The text contains no analysable words.")
            else:
                level = severity(probability, threshold)
                c1, c2 = st.columns(2)
                c1.metric("Phishing Probability", f"{probability:.2%}")
                c2.metric("Risk level", level)
                st.progress(probability)

                if level == "Low":
                    st.success("No alert.")
                elif level == "Medium":
                    st.warning("Alert (medium): possible phishing/spam.")
                else:
                    st.error("Alert (" + level.lower() + "): likely phishing/spam.")

                phishing_words, legitimate_words = explain(cleaned)
                st.write("**Words pointing to phishing/spam:** "
                         + (", ".join(phishing_words) if phishing_words else "none"))
                st.write("**Words pointing to legitimate:** "
                         + (", ".join(legitimate_words) if legitimate_words else "none"))

                st.info("E-mail addresses, links and phone numbers are masked before analysis.")
                with st.expander("Anonymised text"):
                    st.code(cleaned)

elif page == "Alert Centre":
    st.title("Alert Centre")
    st.write("Detection results for the 7,792 test e-mails at the selected threshold.")

    kpi = alert_kpis(scored, threshold)
    critical = int((scored["probability"] >= 0.95).sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Alerts", f"{kpi['alerts']:,}")
    k2.metric("Critical alerts", f"{critical:,}")
    k3.metric("Precision", f"{kpi['precision']:.1%}")
    k4.metric("Recall", f"{kpi['recall']:.1%}")
    k5.metric("False alarms / missed", f"{kpi['false_alarms']} / {kpi['missed']}")

    st.subheader("Alert queue (highest risk first)")
    queue = scored[scored["probability"] >= threshold].sort_values("probability", ascending=False)
    queue = queue.head(50).copy()
    if queue.empty:
        st.write("No alerts at this threshold.")
    else:
        queue["severity"] = queue["probability"].map(lambda p: severity(p, threshold))
        queue["actual"] = np.where(queue["label"] == 1, "Phishing/Spam", "Legitimate")
        st.dataframe(queue[["severity", "probability", "subject", "preview", "actual"]],
                     use_container_width=True, hide_index=True)

    st.subheader("Threshold trade-off")
    rows = []
    for t in np.arange(0.05, 1.0, 0.05):
        values = alert_kpis(scored, t)
        rows.append({"threshold": round(float(t), 2),
                     "precision": values["precision"], "recall": values["recall"]})
    st.line_chart(pd.DataFrame(rows).set_index("threshold"))
    st.caption("A higher threshold gives fewer false alarms but more missed phishing e-mails.")

elif page == "Live Simulation":
    st.title("Live Simulation")
    st.write("Processes e-mails one by one. Scores above the threshold raise an alert.")

    n_mails = st.slider("Number of e-mails", 10, 200, 40, 10)
    delay = st.slider("Seconds between e-mails", 0.0, 1.0, 0.2, 0.1)

    if st.button("Start simulation"):
        stream = scored.sample(n_mails)
        status = st.empty()
        progress = st.progress(0.0)
        table_box = st.empty()

        alerts = []
        counts = {"true_alerts": 0, "false_alarms": 0, "missed": 0}

        for i, (_, row) in enumerate(stream.iterrows(), start=1):
            predicted = row["probability"] >= threshold
            actual = row["label"] == 1
            if predicted and actual:
                counts["true_alerts"] += 1
            elif predicted and not actual:
                counts["false_alarms"] += 1
            elif actual:
                counts["missed"] += 1

            if predicted:
                alerts.insert(0, {
                    "no.": i,
                    "severity": severity(row["probability"], threshold),
                    "probability": row["probability"],
                    "subject": row["subject"],
                    "actual": "Phishing/Spam" if actual else "Legitimate",
                })

            status.markdown(
                f"**Processed {i}/{n_mails}** | alerts: {len(alerts)} | "
                f"correct: {counts['true_alerts']} | false alarms: {counts['false_alarms']} | "
                f"missed: {counts['missed']}")
            progress.progress(i / n_mails)
            if alerts:
                table_box.dataframe(pd.DataFrame(alerts).head(10), use_container_width=True,
                                    hide_index=True)
            time.sleep(delay)

        st.success("Simulation finished.")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write("All models were tested on the same 7,792 e-mails.")

    shown = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    st.dataframe(model_results[shown].style.format({c: "{:.2%}" for c in shown[1:]}),
                 use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("F1 Score")
        st.bar_chart(model_results.set_index("model")[["f1"]])
    with right:
        st.subheader("ROC-AUC")
        st.bar_chart(model_results.set_index("model")[["roc_auc"]])

    show_figure("ROC Curves", "fig8_roc_curves.png")

    st.subheader("Confusion Matrix")
    selected_model = st.selectbox("Model", model_results["model"].tolist())
    selected = model_results[model_results["model"] == selected_model].iloc[0]
    matrix = pd.DataFrame(
        [[int(selected["TN"]), int(selected["FP"])], [int(selected["FN"]), int(selected["TP"])]],
        index=["Actual: legitimate", "Actual: phishing/spam"],
        columns=["Predicted: legitimate", "Predicted: phishing/spam"])
    st.table(matrix)

elif page == "Privacy":
    st.title("Privacy")
    st.write("Federated learning with differential privacy (simulation).")

    st.subheader("Results")
    st.dataframe(privacy_results, use_container_width=True)

    st.subheader("Privacy and model performance")
    dp_results = privacy_results[privacy_results["setting"] == "Federated + DP"].copy()
    dp_results = dp_results.sort_values("epsilon")
    if not dp_results.empty:
        st.line_chart(dp_results.set_index("epsilon")[["roc_auc"]])
    st.info("Smaller epsilon means more noise: stronger privacy, but a less accurate model.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Federated learning**")
        st.write("Clients train on their own e-mails and share only model updates.")
    with col2:
        st.markdown("**Differential privacy**")
        st.write("Noise is added to the e-mail features before training")

    show_figure("Trade-off", "fig9_privacy_tradeoff.png")

elif page == "Clustering":
    st.title("Clustering")
    st.write("K-Means and DBSCAN group similar e-mails. PCA and t-SNE show them in 2D.")

    show_figure("K-Means: choosing k", "fig5_choose_k.png")
    show_figure("DBSCAN: k-distance plot", "fig6_kdistance.png")
    show_figure("PCA and t-SNE", "fig7_pca_tsne.png")

st.divider()
st.caption("CyberSecure Analytics Ltd | Academic AI Cybersecurity Project | 2026")