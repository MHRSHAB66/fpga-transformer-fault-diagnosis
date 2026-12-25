# SP03 follow-up: summary (INTERIM, 2026-12-25)

Full report: `docs/reports/sp03_followup_attention_audit.md`. Branch
`research/sp03-followup-attention-audit`. Test split not loaded.

**Phase A (audit, local, no training): done.**

- **The CNN's near-perfect accuracy is real for the protocol used.** Five checkpoints,
  re-evaluated on validation tokens rebuilt independently from the raw CSVs, reproduce 100% of
  SP03's predictions. All 150 stored metrics recompute exactly. Controls behave as expected:
  zero / constant / random input, untrained models and shuffled labels all score 0.25 balanced
  accuracy.
- **There is no leakage or evaluation error.** The splits are recording-disjoint, all 1,951 raw
  files are distinct by SHA-256, the labels are correct, and no metadata reaches the models.
  A near-duplicate window search is still pending on Kaggle.
- **The comparison protocol is easy, and it was not fully fair to T1:**
  - All 195 validation recordings have a same-setup training recording at a median 1.0 Hz
    speed gap, so the random split tests interpolation.
  - At recording level, T1 and the CNN both score 100%.
  - T1 underfits (98.4% training accuracy, against 99.9% for the CNN), with an untuned shared
    recipe.
  - The checkpoint was selected on the reported set, which flatters T1.
  - Validation contains only 5 Normal recordings.
- **The only discriminating split, unseen highest severity, is confounded.** Bearing
  "severity" in MAFAULDA is an added imbalance mass, and both models call the held-out 35 g
  bearing recordings "imbalance".
- **Perturbations (hypotheses only):** the CNN tolerates block shuffles of 2.56 ms blocks,
  suggesting it relies on local structure. T1 loses 3 pp under a circular shift, suggesting it
  depends on absolute position.

**Next:** a staged Kaggle campaign of about 35–45 GPU session-hours (S2–S9) needs approval.
S1 (about 2 h: reproduction, random-label training, corrected selection protocol) is low cost.
