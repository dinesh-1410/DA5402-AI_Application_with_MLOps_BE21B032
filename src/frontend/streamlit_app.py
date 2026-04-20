"""Streamlit UI — calls backend only via REST (BACKEND_URL)."""

from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def combine_ticket_text(product: str, subject: str, description: str) -> str:
    parts: list[str] = []
    for s in (product, subject, description):
        t = (s or "").strip()
        if t:
            parts.append(t)
    return " ".join(parts)


def _post_json(path: str, payload: dict) -> dict:
    url = f"{BACKEND}{path}"
    try:
        with st.spinner("Please wait…"):
            r = requests.post(url, json=payload, timeout=60)
    except requests.RequestException as exc:
        st.error(
            f"Could not reach the service at `{url}`. "
            f"Ask IT to start the API, or run it locally. ({exc})"
        )
        st.stop()
    try:
        r.raise_for_status()
    except requests.HTTPError:
        detail = (r.text or r.reason or "unknown error")[:400]
        st.error(f"The service returned an error ({r.status_code}). {detail}")
        st.stop()
    return r.json()


def main() -> None:
    st.set_page_config(
        page_title="Support ticket classifier",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.title("Support ticket routing")
    st.caption(
        "Fill in the three boxes below exactly like a real ticket. "
        "We send them together to the assistant in one message (product, then subject, then description)."
    )

    st.info(
        "**Need help?** Open **docs/user_manual.md** in this project for a step-by-step guide."
    )

    tab_predict, tab_feedback, tab_pipeline = st.tabs(
        ["1 — Classify", "2 — Confirm correct type", "For IT staff"]
    )

    with tab_predict:
        st.subheader("Your ticket")
        st.markdown(
            "All three boxes are **required**. Use plain language — same style as when you email support."
        )

        with st.expander("See an example you can copy"):
            st.markdown(
                """
| Box | What to type |
|-----|----------------|
| Product purchased | Wireless Headphones A1 |
| Ticket subject | Refund not received after return |
| Ticket description | I returned the item on March 2. The refund is still not on my card after 10 business days. |
"""
            )

        c1, c2 = st.columns(2)
        with c1:
            product = st.text_input(
                "Product purchased *",
                placeholder="e.g. Wireless Headphones A1",
                help="What product or service is this about?",
            )
        with c2:
            subject = st.text_input(
                "Ticket subject *",
                placeholder="e.g. Refund not received after return",
                help="One short line: what is the issue?",
            )
        description = st.text_area(
            "Ticket description *",
            height=160,
            placeholder="Explain what happened and what you need.",
            help="The full story in your own words.",
        )

        product_ok = bool(product.strip())
        subject_ok = bool(subject.strip())
        description_ok = bool(description.strip())
        combined_preview = combine_ticket_text(product, subject, description)

        missing = []
        if not product_ok:
            missing.append("product purchased")
        if not subject_ok:
            missing.append("ticket subject")
        if not description_ok:
            missing.append("ticket description")
        if missing:
            st.info("Still needed: **" + "**, **".join(missing) + "**.")

        if product_ok and subject_ok and description_ok:
            with st.expander("Preview of the message sent to the assistant", expanded=False):
                st.text(combined_preview)

        if st.button("Get prediction", type="primary", use_container_width=True):
            if not (product_ok and subject_ok and description_ok):
                st.warning("Please fill in all three boxes before continuing.")
            else:
                data = _post_json("/predict", {"text": combined_preview})
                st.success(
                    f"**Suggested ticket type:** {data['label']}  "
                    f"(confidence {data['confidence']:.0%})"
                )
                st.info(f"**Save this ID for step 2:** `{data['request_id']}`")
                st.session_state["last_request_id"] = data["request_id"]
                st.session_state["last_ticket_text"] = combined_preview

    with tab_feedback:
        st.subheader("Confirm the correct ticket type")
        st.markdown(
            "If you already know the right **ticket type** (same wording your company uses), enter it here. "
            "This helps us measure mistakes and improve the assistant."
        )
        rid = st.text_input(
            "Request ID *",
            value=st.session_state.get("last_request_id", ""),
            help="Copy the ID shown after you clicked Get prediction.",
        )
        true_label = st.text_input(
            "Correct ticket type *",
            help="Must match the labels used when the assistant was trained.",
        )
        ticket_echo = st.session_state.get("last_ticket_text", "")

        if st.button("Submit confirmation", type="primary", use_container_width=True):
            if not rid.strip() or not true_label.strip():
                st.warning("Please enter both the request ID and the correct ticket type.")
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
                st.success(
                    f"Thank you — your confirmation was saved. "
                    f"Current error rate across feedback: **{rate:.1%}**"
                    if rate is not None
                    else "Thank you — your confirmation was saved."
                )

    with tab_pipeline:
        st.subheader("For IT / MLOps (not needed for daily use)")
        st.markdown(
            """
            - **DVC** — `dvc repro`: ingest → features → train → evaluate  
            - **MLflow** — experiment `ticket-classifier`  
            - **Airflow** — scheduled ingestion and retraining  
            - **Prometheus / Grafana** — health metrics from the API  
            """
        )


if __name__ == "__main__":
    main()
