import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "app" / "models"


def run(name):
    cells = json.loads((ROOT / "notebooks" / f"{name}_used_cars.ipynb").read_text(encoding="utf-8"))["cells"]
    scope = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), scope)
    plt.close("all")
    return scope


def classification(y_true, y_pred):
    return {"Accuracy": accuracy_score(y_true, y_pred), "F1 (weighted)": f1_score(y_true, y_pred, average="weighted")}


MODELS.mkdir(exist_ok=True)
os.chdir(ROOT / "notebooks")
metrics = {}
for key, name in [("SVM", "svm"), ("KNN", "knn"), ("Decision Tree", "decision_tree")]:
    s = run(name)
    metrics[key] = {**classification(s["y_test"], s["y_pred"]), "threshold": float(s["PRICE_THRESHOLD"])}

s = run("linear_regression")
threshold = float(s["y3_train"].median())
metrics["Linear Regression"] = {
    **classification(s["y3_test"] > threshold, s["y3_pred"] > threshold),
    "R²": r2_score(s["y3_test"], s["y3_pred"]),
    "MAE ($)": mean_absolute_error(s["y3_test"], s["y3_pred"]),
    "threshold": threshold,
}
(MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
