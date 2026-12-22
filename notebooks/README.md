# Submission notebook

This is a code competition: the submission is a Kaggle notebook that runs without internet within
9 hours and answers the competition's evaluation API, which serves one sequence at a time.

Approach:

- Build a wheel of this package (`uv build`; the configs are bundled inside the wheel) and upload
  it, together with `outputs/<exp>/model.joblib`, as a private Kaggle Dataset.
- Keep the notebook thin: install the wheel, create a `Predictor`, and hand its `predict_one` to
  the inference server. No logic lives in the notebook.

```python
!pip install --no-index --no-deps /kaggle/input/<your-dataset>/cmi_wrist_sensor-*.whl

import pandas as pd
import polars as pl
import kaggle_evaluation.cmi_inference_server

from cmi_wrist_sensor.config import load_config
from cmi_wrist_sensor.predict import Predictor

cfg = load_config("exp000", paths="kaggle")
predictor = Predictor("/kaggle/input/<your-dataset>/model.joblib", cfg.raw)


def predict(sequence: pl.DataFrame, demographics: pl.DataFrame) -> str:
    return predictor.predict_one(sequence.to_pandas(), demographics.to_pandas())


server = kaggle_evaluation.cmi_inference_server.CMIInferenceServer(predict)
server.serve()  # when scoring; use server.run_local_gateway(...) to test, see the official demo notebook
```

Check the exact module and class names against the competition's official demo notebook before
the first submission.
