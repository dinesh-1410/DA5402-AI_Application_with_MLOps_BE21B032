"""Streamlit UI — calls backend only via REST (BACKEND_URL)."""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

_LABELS = (
    "ACCOUNT, ORDER, REFUND, CONTACT, PAYMENT, FEEDBACK, SHIPPING, "
    "INVOICE, DELIVERY, SUBSCRIPTION, CANCEL"
)

_SAMPLE = """Product: Boat Rockerz 558
Description: Refund requested March 2; not credited after 10 business days.
Example prediction: REFUND"""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _user_manual_markdown() -> str:
    path = Path(__file__).resolve().parent / "user_manual.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return f"*Could not load `{path}`. See `src/frontend/user_manual.md`.*"
   


def _architecture_image() -> Path:
    return Path(__file__).resolve().parent / "Architecture Overview.jpeg"


def _styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.0rem;
            padding-bottom: 3rem;
            max-width: 42rem;
        }
        h1, h3 {
            font-size: 1.5rem;
            font-weight: 600;
            color: #111827;
            letter-spacing: -0.03em;
            line-height: 1.2;
            margin: 0 0 0.15rem 0;
        }
        .subtitle {
            color: #6b7280;
            font-size: 0.9rem;
            margin: 0 0 1.25rem 0;
        }
        hr.solid {
            border: 0;
            border-top: 1px solid #e5e7eb;
            margin: 1rem 0 1.25rem 0;
        }
        div[data-testid="stTabs"] button p {
            font-size: 0.875rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _post_json(path: str, payload: dict) -> dict:
    url = f"{BACKEND}{path}"
    try:
        with st.spinner("Contacting API…"):
            r = requests.post(url, json=payload, timeout=60)
    except requests.RequestException as exc:
        st.error(f"Could not reach `{url}`. Check that the API is running. ({exc})")
        st.stop()
    try:
        r.raise_for_status()
    except requests.HTTPError:
        detail = (r.text or r.reason or "unknown error")[:400]
        st.error(f"Request failed ({r.status_code}). {detail}")
        st.stop()
    return r.json()


def main() -> None:
    st.set_page_config(
        page_title="Ticket classifier",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _styles()

    st.markdown("### Ticket classifier")
    st.markdown(
        '<p class="subtitle">Route support tickets using description text.</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="solid"/>', unsafe_allow_html=True)

    with st.expander("User guide", expanded=False):
        st.markdown(_user_manual_markdown())

    tab_a, tab_b, tab_c = st.tabs(["Classify", "Feedback", "Operations"])

    with tab_a:
        st.markdown("**New ticket**")
        st.markdown(
            f"***The model predicts the ticket type based on the Ticket Description.***  \n"
            f"Supported ticket types: {_LABELS}.",
        )

        with st.expander("Sample values"):
            st.code(
                "Product: Boat Rockerz 558\n"
                "Description: Refund requested March 2. But the refund is not credited after 10 business days.\n"
                "Predicted ticket type: REFUND (confidence: 95%)",
                language="text",
            )
       

        product = st.text_input(
            "Product",
            placeholder="Product name",
            help="Saved with the request ID.",
        )
        description = st.text_area(
            "Description",
            height=160,
            placeholder="Please describe the issue in detail.",
            help="This text is sent to the classifier to predict the ticket type.",
        )

        has_text = bool(description.strip())
        if not has_text:
            st.caption("Description is required.")

        if st.button("Predict ticket type", type="primary", use_container_width=True):
            if not has_text:
                st.warning("Please enter a description first.")
            else:
                payload: dict = {"text": description.strip()}
                if product.strip():
                    payload["product_purchased"] = product.strip()
                data = _post_json("/predict", payload)
                st.success(
                    f"**{data['label']}** · {data['confidence']:.0%} confidence"
                )
                st.code(data["request_id"], language="text")
                st.caption("Request ID — use in Feedback if you want to submit a correction.")
                if product.strip():
                    st.caption(f"Product logged: {product.strip()}")
                st.session_state["last_request_id"] = data["request_id"]
                st.session_state["last_ticket_text"] = description.strip()

    with tab_b:
        st.markdown("**Label correction**")
        st.caption(
            "If the predicted ticket type was wrong, record the correct ticket type. "
            "Use the same labels as in training data. (ACCOUNT, ORDER, REFUND, CONTACT, PAYMENT, FEEDBACK, SHIPPING, INVOICE, DELIVERY, SUBSCRIPTION, CANCEL)"
        )
        rid = st.text_input(
            "Request ID",
            value=st.session_state.get("last_request_id", ""),
            help="From the Classify tab after a prediction.",
        )
        true_label = st.text_input(
            "Correct ticket type",
            help="Must match the ticket types: ACCOUNT, ORDER, REFUND, CONTACT, PAYMENT, FEEDBACK, SHIPPING, INVOICE, DELIVERY, SUBSCRIPTION, CANCEL.",
        )
        ticket_echo = st.session_state.get("last_ticket_text", "")

        if st.button("Submit feedback", type="primary", use_container_width=True):
            if not rid.strip() or not true_label.strip():
                st.warning("Request ID and correct ticket type are both required.")
            else:
                out = _post_json(
                    "/feedback",
                    {
                        "request_id": rid.strip(),
                        "true_label": true_label.strip(),
                        "ticket_text": ticket_echo or None,
                    },
                )
                rate = out.get("error_rate")
                pairs = out.get("feedback_pairs", 0)
                if rate is not None:
                    st.success(
                        f"Saved. Rolling error rate on feedback pairs: **{rate:.1%}** "
                        f"({pairs} pairs)."
                    )
                else:
                    st.success(
                        f"Saved. Monitoring metrics activate after enough feedback pairs "
                        f"(currently **{pairs}**)."
                    )

    with tab_c:
        st.markdown("**MLOps stack overview**")
        st.caption(
            "Layers: user & routing → API & persistence → orchestration & versioning → observability."
        )
        img = _architecture_image()
        if img.is_file():
            st.image(str(img), use_container_width=True)
        else:
            st.warning(
                f"Architecture diagram not found at `{img}`. "
                "Add **Architecture Overview.jpeg** next to `streamlit_app.py`."
            )
        st.markdown(
            """
| Component | Role |
|----------|------|
| **Nginx** | TLS; routes `/` to this UI and `/api/*` to FastAPI |
| **FastAPI** | Inference; encrypted feedback SQLite; `/metrics` for Prometheus |
| **Airflow** | DAGs: ingest feedback → DVC → trigger retrain |
| **DVC** | `dvc repro` pipeline (data → features → train → evaluate) |
| **MLflow** | Experiment tracking |
| **Prometheus / Grafana / Alertmanager** | Metrics, dashboards, alerts → webhook → Airflow |
            """.strip()
        )


if __name__ == "__main__":
    main()
