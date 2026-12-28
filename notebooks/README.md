# Submission notebook

This is a code competition: the submission is a Kaggle notebook that runs without internet within
9 hours and answers the competition's evaluation API, which serves one sequence at a time.

The notebook is generated, not written by hand: `cmi kaggle sub-build --exp <exp>` writes
`kaggle_jobs/<exp>_sub/` (see `src/cmi_wrist_sensor/kaggle_submit.py`). It

- installs the package (embedded as a wheel) and the pinned libraries (private dependency
  dataset), exactly as the training job does;
- loads `outputs/<exp>/model.joblib` from the attached output of the training job
  (`cmi kaggle push`), so the model is never uploaded again; for an ensemble experiment
  (`ensemble.members`) it attaches every member's training job and averages their probabilities;
- hands `Predictor.predict_one` to `kaggle_evaluation.cmi_inference_server.CMIInferenceServer`.

On a normal run it answers a local gateway on the two public test sequences; when Kaggle scores
a submission (`KAGGLE_IS_COMPETITION_RERUN`) it serves the hidden test set. No logic lives in
the notebook.

```bash
uv run cmi kaggle sub-push   --exp exp021
uv run cmi kaggle sub-status --exp exp021
uv run cmi kaggle submit     --exp exp021
```
