# Data provenance

## Dataset

- **Name:** Bitext — Customer Support LLM Chatbot Training Dataset
- **Source:** https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- **Size:** ~26.8k utterances (we dedupe on (text, label) in `src/data/ingest.py`).
- **Domain:** Customer Relationship Management (CRM) support chat.

## Why this dataset

The project's problem statement is **multi-class routing of CRM support tickets**. The Bitext dataset contains real user-style utterances paired with 11 coarse support categories (ACCOUNT, ORDER, REFUND, SHIPPING, PAYMENT, FEEDBACK, DELIVERY, SUBSCRIPTION, CANCEL, CONTACT, INVOICE), which is the correct shape for our ticket-type classifier.

An earlier attempt used `suraj520/customer-support-ticket-dataset` from Kaggle; inspection of `data/interim/tickets.csv` showed the body text was templated with unfilled placeholders like `{product_purchased}`, producing near-identical boilerplate across classes. The resulting TF-IDF + LR model scored ≈ 0.20 weighted F1 (random for 5 classes). Switching to Bitext restores real class-discriminative signal without any code changes elsewhere in the pipeline.

## Feature map (contract)

Kept deliberately stable so that ingest, UI, and tests do not change with future dataset swaps.

| Internal schema column | Bitext source field | Used by classifier? | Notes |
|------------------------|----------------------|---------------------|-------|
| `Ticket ID`            | row index            | no                  | 1-based |
| `Product Purchased`    | `""` (raw CSV)       | **no**              | Captured live by the Streamlit UI and stored in the `predictions` table next to `request_id` for business traceability. Never used as a model feature. |
| `Ticket Subject`       | `""` (raw CSV)       | no                  | Retained for schema compatibility only. |
| `Ticket Description`   | `instruction`        | **yes — the only input** | TF-IDF is fit on this column. |
| `Ticket Type`          | `category`           | target              | Ground-truth label. |

`src/data/ingest.py` enforces this contract via `CANONICAL_TEXT_COLUMNS = ("Ticket Description",)` and `TARGET_LABEL_COL = "Ticket Type"`.

### Why Product Purchased is kept in the UI but not the model

- **Business traceability** — an analyst can look up *all tickets for Product X* via `SELECT request_id, pred_label FROM predictions WHERE product_purchased = 'X'`.
- **No leakage risk** — the classifier never sees it, so cross-product drift cannot silently distort evaluation.
- **Schema stability** — raw CSVs keep all 5 columns so swapping datasets (Kaggle → Bitext → …) requires zero pipeline changes.

## Reproducing

```powershell
py -3.12 scripts/fetch_bitext.py
py -3.12 -m dvc add data/raw/tickets.csv
py -3.12 -m dvc repro
```

First-time DVC users should also run `py -3.12 scripts/ensure_feedback_db.py` before `dvc repro` so the `data/feedback/ground_truth.db` dependency exists.

## Baseline metrics (for reference)

| Stage | Metric | Value |
|-------|--------|-------|
| train | `weighted_f1_train` | ~0.999 |
| evaluate | `weighted_f1_test` | ~0.998 |

These are stored in MLflow under experiment `ticket-classifier` and in `models/metrics.json`.
