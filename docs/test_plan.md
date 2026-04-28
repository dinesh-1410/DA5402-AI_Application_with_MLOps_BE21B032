# Test plan

## Acceptance criteria

| ID | Criterion | How verified |
|----|-----------|--------------|
| A1 | Weighted F1 &gt; 0.85 on hold-out | `models/metrics.json` after `dvc repro evaluate` |
| A2 | `/health` always 200 when process up | `tests/test_api.py` |
| A3 | `/ready` 200 only with artifacts present | `tests/test_api.py` |
| A4 | Feedback updates error metric | `tests/test_api.py` |
| A5 | TF-IDF stage independent of train | Separate DVC stages + `tests/test_features.py` |
| A6 | Feature map: `Ticket Description` only → `text`, `Ticket Type` → `label` | `tests/test_ingest.py`, `docs/data_provenance.md` |

## Automated tests (pytest)

| Case | File | Expect |
|------|------|--------|
| Text cleaning | `test_preprocess.py` | Lowercase / whitespace normalized |
| PSI helper | `test_drift.py` | Near-zero PSI when dist matches |
| Ingest + features | `test_features.py` | Interim + `vectorizer.joblib` exist |
| Ingest feature map | `test_ingest.py` | `text` contains description only; wrong `label_column` rejected |
| API | `test_api.py` | health, ready, predict, feedback, metrics |

## Test report (template)

Run: `py -3.12 -m pytest tests/ -v`

Fill after run:

- Total: ___
- Passed: ___
- Failed: ___
- Skipped: ___

## Manual demo checklist

- [ ] Streamlit predict returns label + request ID.
- [ ] Feedback tab stores ground truth; Grafana error-rate panel moves.
- [ ] MLflow UI shows train + evaluate runs with `git_commit` tag.
- [ ] Airflow: trigger `retraining_pipeline` after creating flag file.
- [ ] Drift / error alert path: Alertmanager → backend `POST /webhooks/alertmanager/trigger-ingestion` → Airflow `ingestion_pipeline` run (or simulate with `curl` to the webhook with valid Airflow credentials in `.env`).
