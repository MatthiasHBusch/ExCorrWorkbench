"""How much does the measurement method move a prediction? The source of the numbers in the hint at the field
"method" of the page Predict (web/predict.js) and in the README.

For a random sample of training rows, each model fitted on every row predicts again with only the method swapped:
the row's own method against each of the three common ones (weight loss, potentiodynamic polarization, impedance)
and against no method. Printed: the median and the 90 % quantile of the absolute change in IP per model.

    .venv/Scripts/python tools/method_effect.py <excorr_v2_0.parquet> [rows, default 4000]

Fits compact, knn and gp once (about a minute). With build f51ccae9a5cf and 4,000 rows (seed 0) on 2026-12-15:
compact  median 0.016 / 0.015 / 0.028, 90 % quantile 0.090 / 0.091 / 0.135 (weight loss / polarization / impedance);
         no method: 0.056, 0.145
knn      0 everywhere (it does not read the method)
gp       median 0.038 / 0.038 / 0.058, 90 % quantile 0.216 / 0.248 / 0.238; no method: 0.055, 0.179
The rows are training rows, so this is the models' sensitivity where they have data, not a test on new compounds.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from excorr_workbench.modeling import predict, rows  # noqa: E402

METHODS = ["weight loss", "potentiodynamic polarization", "impedance", "(none)"]


def main(data, n=4000):
    d = rows.load(data)
    idx = np.random.default_rng(0).choice(len(d), min(n, len(d)), replace=False)
    s = d.iloc[idx].reset_index(drop=True)
    s.attrs.update(d.attrs)
    print(f"build {d.attrs.get('build')}, {len(d):,} rows, sample {len(s):,}")
    print(f"{'model':8} {'method':30} {'median |change|':>16} {'90 % quantile':>14}")
    for name in ("compact", "knn", "gp"):
        m = predict.fit(name, d)
        base = m.predict(s)[0]
        for meth in METHODS:
            t = s.copy()
            t["Method"] = pd.Categorical([meth] * len(t), categories=d["Method"].cat.categories)
            t.attrs.update(d.attrs)
            diff = np.abs(m.predict(t)[0] - base)
            print(f"{name:8} {meth:30} {np.median(diff):16.3f} {np.quantile(diff, 0.9):14.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
