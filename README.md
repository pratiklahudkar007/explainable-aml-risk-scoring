# Explainable AML transaction risk scoring
**Portfolio demonstration · 25 December 2026 · 15:00 IST**

An independently developed, reproducible financial-crime analytics prototype for investigation teams with limited analyst capacity. It compares a transparent rule score, an unsupervised Isolation Forest, and supervised models shortlisted with PyCaret—not simply the model with the highest accuracy.

> **Scope:** Entirely synthetic data and simulated labels. No bank, employer, client, individual, or real investigation is represented. A high score is a triage recommendation, not evidence of money laundering, guilt, or a regulatory filing decision. Human review is mandatory.

## Business problem and delivered outputs

A transaction monitoring team must prioritise a limited examination queue. A useful model should rank uncertain alerts better than simple baselines, explain why each record was prioritised, and demonstrate what the same review budget captures. This project produces:

- 12,000 reproducible synthetic transactions across 1,500 accounts and nine risk signals.
- Exploratory statistics (distribution summaries, classical and modified z-score diagnostics, Spearman correlation).
- Grouped validation and a PyCaret model-comparison leaderboard with cross-validation and tuning, plus a dependency-light scikit-learn alternative.
- A separate 3,000-transaction holdout comparison, precision-recall plot and review-capacity metrics.
- A ranked analyst queue with sensitivity-based reason codes, plus automated tests.

## Architecture

```
Synthetic generator
   -> Account-disjoint train / validation / holdout
   -> Train-only EDA, grouped cross-validation
   -> PyCaret model comparison and tuning
   -> Final refit on development partitions
   -> Untouched holdout evaluation and baseline comparison
   -> Ranked review queue + local sensitivity reason codes
```

## Run locally (Python 3.11)

PyCaret 3.3.2 supports Python 3.9–3.11, not 3.12. Use a separate 3.11 virtual environment. This run used Python 3.11.18; dependencies are pinned for compatibility.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_aml
python run_analysis.py --engine pycaret --out results
```

On Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate`, then the same pip and Python commands. Dependency installation requires one-time internet access; subsequent data generation, fitting, and evaluation are offline and require no API keys.

Optional fallback with Python 3.12: install `requirements-sklearn.txt` and run `python run_analysis.py --engine sklearn --out results`. This uses grouped scikit-learn model comparisons, not PyCaret. Outputs are explicitly labelled by engine so results are not conflated.

## Data and leakage controls

`synthetic_transactions.csv` contains fictitious IDs, amounts in arbitrary currency units, generated contextual transaction features, and a stochastic simulated binary label. Feature groups include amount relative to historical account magnitude, generated prior-window counts, new-counterparty flag, account tenure, activity/channel indicators, and prior alert context. These stand in for point-in-time features; the toy generator does not reconstruct event histories. A real implementation must use point-in-time joins and audited reference tables.

Account IDs and transaction IDs are used only for grouping and case routing, never as model predictors. A seeded group shuffle divides 900 training accounts (7,200 rows), 225 internal validation accounts (1,800 rows), and 375 final test accounts (3,000 rows). The accounts do not overlap. Four-fold GroupKFold on training selects a model, then tuning and internal validation are performed before refitting on the two development partitions. The final 25% account-disjoint holdout is untouched until evaluation. Data statistics use training alone; preprocessing occurs inside model pipelines during cross-validation.

Because this generator has no actual event time, temporal generalisation is not tested. Real deployments need an additional forward-in-time evaluation with account and entity leakage checks.

## Model selection

PyCaret's classification experiment compares logistic regression, decision tree, random forest and gradient boosting using 4-fold GroupKFold. A custom average-precision metric measures ranking quality for imbalanced labels. The best candidate is tuned on training folds; validation is reported before final refit. The final holdout is then scored once for comparison to baselines. This is preferable to an accuracy-only leaderboard; a threshold of 0.5 can be inappropriate when positive cases are rare.

For documentation, see [PyCaret model training and comparison](https://pycaret.gitbook.io/docs/get-started/functions/train), [PyCaret tuning](https://pycaret.gitbook.io/docs/get-started/functions/optimize), and [PyCaret 3.3.2](https://pypi.org/project/pycaret/3.3.2/).

## Evaluation and review-capacity interpretation

The review capacity is an illustrative 5% of the final test cases (150 transactions). Precision at capacity means the fraction of reviewed examples with a simulated positive label; recall at capacity means the fraction of all synthetic positives reached within that budget. Average precision is the non-interpolated area under the precision–recall curve; Brier scores are included only for probability-like classifier scores. ROC AUC is secondary.

## Verified example run: PyCaret (Python 3.11.18)

12,000 synthetic rows; 3,000 untouched holdout rows, including 210 simulated positives (7%). The selected tuned model was logistic regression. Grouped validation AP before refit: 0.1607.

| Holdout method | Average precision | ROC AUC | Captured at 150 | Precision at 150 | Recall at 150 | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Constant prevalence | 0.0700 | 0.5000 | 11 | 7.3% | 5.2% | 139 |
| Rule score | 0.1179 | 0.6505 | 26 | 17.3% | 12.4% | 124 |
| Isolation Forest | 0.1322 | 0.6471 | 31 | 20.7% | 14.8% | 119 |
| PyCaret-selected logistic regression | 0.1444 | 0.6734 | 30 | 20.0% | 14.3% | 120 |

![Synthetic holdout precision–recall curves](precision_recall.png)

The selected classifier leads on overall AP, but Isolation Forest captures one more simulated positive at this specific budget. This is why the CV optimisation metric and operational capacity objective must both be reviewed rather than declaring a universal winner. The selected classifier's Brier score is 0.2261 versus 0.0652 for the constant prevalence baseline; tuned class balancing makes its scores poorly calibrated as probabilities. They are used for ranking only. Calibration and threshold selection using new development data are next steps, not post-holdout retuning.

Initial PyCaret cross-validation AP leaderboard: logistic regression 0.1351, gradient boosting 0.1181, random forest 0.1069, decision tree 0.0655. Tuning lifted the training-fold mean AP to 0.1362. These are synthetic experiment results, not real-world fraud detection claims.

**Verification:** the full PyCaret pipeline ran end to end; all five unit tests passed in the same Python 3.11 environment. The independent scikit-learn fallback was also run successfully in Python 3.12.

## Repository contents
- `aml_core.py`: synthetic data, grouped splitting, EDA, baselines, metrics and explanations.
- `run_analysis.py`: full comparison, tuning, evaluation and queue-generation entry point.
- `test_aml.py`, `test-results.txt`: automated checks and observed run output.
- `requirements.txt`, `requirements-lock.txt`, `requirements-sklearn.txt`: pinned dependencies, exact tested environment and offline-friendly fallback.
- `synthetic_transactions.csv`, `statistics.csv`, `spearman_correlation.csv`: generated dataset and training-only summaries.
- `pycaret_leaderboard.csv`, `pycaret_tuning.csv`, `evaluation.json`, `precision_recall.png`, `investigation_queue.csv`: actual outputs of the PyCaret run.
- `sklearn_leaderboard.csv`: separately verified fallback ranking.

## Reason codes

For each ranked case, replace one feature at a time with its development median and re-score. Positive score changes from this perturbation are surfaced as local sensitivity reasons. They are not additive SHAP values, causal explanations, or statements of wrongdoing. The perturbation can create unrealistic feature combinations; validate explanation stability and plausibility before deployment. The analyst queue contains IDs, score, up to three reasons and a pending-review status; labels are intentionally omitted.

## Production readiness and consulting deliverable

- Establish documented label definition, point-in-time accuracy, data lineage, QA, and an independently reviewed train/validation/test protocol.
- Validate on real, authorized and appropriately de-identified records; monitor precision, recall, false positives, calibration, drift and workload across appropriate cohorts.
- Define model owner, versioned decision documentation, escalation thresholds, investigation feedback, override policy and periodic governance review.
- Integrate with an existing case management workflow under compliance and security review; never automatically file a report or restrict someone's account based on this model.
- Convert the demonstrated workflow into a client-specific proof of concept only after data/security and operational requirements are known.

This is a technical demonstration, not a claim about actual client performance or a proof of regulatory compliance.
