# %% [markdown]
# # CCS4602 Neural Network Project: Banknote Authentication (MLP)
# Run in VS Code: open this file, click "Run Cell" above each `# %%` block (Jupyter extension),
# or run everything with `python train.py`.
#
# Dataset: UCI Banknote Authentication (id 267), 1,372 rows, 4 numeric features, 2 classes.
# https://archive.ics.uci.edu/dataset/267/banknote+authentication

# %% 1. Imports and settings
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # running as a notebook cell
    BASE_DIR = Path.cwd()

DATA_PATH = Path(os.environ.get("BANKNOTE_CSV", BASE_DIR / "data" / "data_banknote_authentication.txt"))
MODEL_DIR = BASE_DIR / "model"
FIG_DIR = BASE_DIR / "figures"
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

SEED = 42
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
TARGET = "class"
CLASS_NAMES = {0: "Authentic", 1: "Inauthentic"}  # UCI: class 0 = genuine, 1 = forged
sns.set_theme(style="whitegrid")

# %% 2. Load the dataset
def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading local file: {DATA_PATH}")
        # Robust line-by-line parser: keeps only lines with 5 numeric values
        # (4 features + class). Comment/header/blank/text lines are skipped.
        rows, skipped = [], 0
        with open(DATA_PATH, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.replace(";", ",").replace("\t", ",").split(",")]
                try:
                    if len(parts) < 5:
                        raise ValueError
                    rows.append([float(p) for p in parts[:5]])
                except ValueError:
                    skipped += 1
        if skipped:
            print(f"WARNING: skipped {skipped} non-data line(s) (header/comment text) in the data file.")
        if not rows:
            raise ValueError("No numeric data rows found. Is this the right file?")
        df = pd.DataFrame(rows, columns=FEATURES + [TARGET])
    else:
        print("Local file not found; downloading with ucimlrepo (needs internet)...")
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=267)
        df = ds.data.features.copy()
        df.columns = FEATURES
        df[TARGET] = ds.data.targets.iloc[:, 0].values
    df[TARGET] = df[TARGET].astype(int)
    assert set(df[TARGET].unique()) <= {0, 1}, "Class column must contain only 0 and 1"
    assert all(pd.api.types.is_float_dtype(df[f]) for f in FEATURES), "Features must be numeric"
    return df


df = load_data()
print("Shape:", df.shape)
df.head()

# %% 3. Exploratory data analysis
print(df.info())
print("\nMissing values per column:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nClass distribution:\n", df[TARGET].value_counts().rename(CLASS_NAMES))
df.describe().T

# %% 3a. EDA figures
fig, ax = plt.subplots(figsize=(4.5, 3.5))
sns.countplot(x=df[TARGET].map(CLASS_NAMES), ax=ax, hue=df[TARGET].map(CLASS_NAMES), legend=False)
ax.set_title("Class distribution"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG_DIR / "eda_class_distribution.png", dpi=200); plt.show()

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, feat in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=feat, hue=df[TARGET].map(CLASS_NAMES), kde=True, ax=ax, bins=30)
    ax.set_title(f"Distribution of {feat}")
fig.tight_layout(); fig.savefig(FIG_DIR / "eda_histograms.png", dpi=200); plt.show()

fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
for ax, feat in zip(axes, FEATURES):
    sns.boxplot(data=df, x=df[TARGET].map(CLASS_NAMES), y=feat, hue=df[TARGET].map(CLASS_NAMES),
                ax=ax, legend=False)
    ax.set_xlabel(""); ax.set_title(feat)
fig.tight_layout(); fig.savefig(FIG_DIR / "eda_boxplots.png", dpi=200); plt.show()

fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation heatmap")
fig.tight_layout(); fig.savefig(FIG_DIR / "eda_correlation.png", dpi=200); plt.show()

pp = sns.pairplot(df.assign(label=df[TARGET].map(CLASS_NAMES)), vars=FEATURES, hue="label",
                  corner=True, plot_kws={"s": 12, "alpha": 0.6})
pp.savefig(FIG_DIR / "eda_pairplot.png", dpi=150); plt.show()

# %% 4. Preprocessing
# - No missing values -> no imputation needed.
# - Drop exact duplicate rows BEFORE splitting so identical rows cannot appear in both train and test.
# - Target is already numeric 0/1 -> no encoding needed.
# - Split first (stratified), then fit the scaler on the TRAIN set only (no data leakage).
# - StandardScaler: MLPs are trained by gradient descent and are sensitive to feature scale.
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Dropped {n_before - len(df)} duplicate rows -> {len(df)} rows remain")

X = df[FEATURES].values
y = df[TARGET].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Train class counts:", np.bincount(y_train), " Test class counts:", np.bincount(y_test))

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# %% 5. MLP configurations (different size, depth, activation, learning rate, iterations)
COMMON = dict(solver="adam", random_state=SEED)
CONFIGS = {
    "A_tiny":   dict(hidden_layer_sizes=(2,),         activation="relu", learning_rate_init=0.001, max_iter=50),
    "B_small":  dict(hidden_layer_sizes=(8,),         activation="relu", learning_rate_init=0.001, max_iter=300),
    "C_medium": dict(hidden_layer_sizes=(16, 8),      activation="relu", learning_rate_init=0.001, max_iter=500),
    "D_large":  dict(hidden_layer_sizes=(64, 32, 16), activation="tanh", learning_rate_init=0.01,  max_iter=500),
}
print(pd.DataFrame(CONFIGS).T)

# %% 6. Train, evaluate on the test set, and cross-validate on the training set
def count_params(m):
    return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models, rows, cms, reports = {}, [], {}, {}

for name, params in CONFIGS.items():
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = MLPClassifier(**params, **COMMON).fit(X_train_s, y_train)
    train_time = time.time() - t0
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

    y_pred = model.predict(X_test_s)
    # Pipeline so the scaler is re-fit inside every CV fold (no leakage)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv_scores = cross_val_score(make_pipeline(StandardScaler(), MLPClassifier(**params, **COMMON)),
                                    X_train, y_train, cv=cv, scoring="f1")

    models[name] = model
    cms[name] = confusion_matrix(y_test, y_pred)
    reports[name] = classification_report(y_test, y_pred, target_names=list(CLASS_NAMES.values()), digits=4)
    rows.append({
        "config": name,
        "hidden_layers": str(params["hidden_layer_sizes"]),
        "activation": params["activation"],
        "lr": params["learning_rate_init"],
        "max_iter": params["max_iter"],
        "iterations_used": int(model.n_iter_),
        "converged": converged,
        "params": count_params(model),
        "train_acc": accuracy_score(y_train, model.predict(X_train_s)),
        "test_acc": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "cv_f1_mean": cv_scores.mean(),
        "cv_f1_std": cv_scores.std(),
        "train_time_s": round(train_time, 3),
    })

results = pd.DataFrame(rows).set_index("config")
results.round(4).to_csv(FIG_DIR / "results_table.csv")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(results.round(4))
for name, rep in reports.items():
    print(f"\n===== {name} =====\n{rep}")
with open(FIG_DIR / "classification_reports.txt", "w", encoding="utf-8") as f:
    for name, rep in reports.items():
        f.write(f"===== {name} =====\n{rep}\n")

# %% 7. Figures: confusion matrices, loss curves, comparison bar chart
fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=list(CLASS_NAMES.values()), yticklabels=list(CLASS_NAMES.values()))
    ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=200); plt.show()

for name, cm in cms.items():  # one file per configuration for the report
    fig, ax = plt.subplots(figsize=(4, 3.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=list(CLASS_NAMES.values()), yticklabels=list(CLASS_NAMES.values()))
    ax.set_title(f"Confusion matrix: {name}"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"confusion_{name}.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.2))
for name, m in models.items():
    ax.plot(m.loss_curve_, label=name)
ax.set_xlabel("Iteration (epoch)"); ax.set_ylabel("Training loss"); ax.set_yscale("log")
ax.set_title("Training loss curves"); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "loss_curves.png", dpi=200); plt.show()

metric_cols = ["test_acc", "precision", "recall", "f1"]
fig, ax = plt.subplots(figsize=(8, 4))
results[metric_cols].plot(kind="bar", ax=ax, rot=0)
lo = max(0.0, results[metric_cols].min().min() - 0.02)
ax.set_ylim(lo, 1.005); ax.set_title("Test-set metrics by configuration"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG_DIR / "metrics_comparison.png", dpi=200); plt.show()

# %% 8. Select the final model
# Selection uses 5-fold CV F1 on the TRAINING data only (not the test set).
# Ties (within 0.002) go to the model with fewer parameters (simpler = less overfitting risk).
best_cv = results["cv_f1_mean"].max()
candidates = results[results["cv_f1_mean"] >= best_cv - 0.002]
final_name = candidates["params"].idxmin()
final_model = models[final_name]
print(f"Final model: {final_name}")
print(results.loc[[final_name]].round(4).T)

# %% 9. Save model, scaler and metadata (the app loads these; it never retrains)
joblib.dump(final_model, MODEL_DIR / "mlp_model.joblib")
joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

rng = np.random.RandomState(SEED)
samples = []
for cls in (0, 1):  # 3 held-out test rows per class for the app's "load sample" buttons
    idx = rng.choice(np.where(y_test == cls)[0], size=3, replace=False)
    for i in idx:
        samples.append({"features": dict(zip(FEATURES, map(float, X_test[i]))),
                        "true_label": CLASS_NAMES[cls]})

meta = {
    "features": FEATURES,
    "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
    "feature_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES},
    "final_config": final_name,
    "final_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CONFIGS[final_name].items()},
    "test_metrics": {k: float(results.loc[final_name, k]) for k in metric_cols},
    "samples": samples,
    "dataset": "UCI Banknote Authentication (id 267)",
}
with open(MODEL_DIR / "meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("Saved:", [p.name for p in MODEL_DIR.iterdir()])

# %% 10. Reload check (proves the saved artifacts reproduce the same predictions)
m2 = joblib.load(MODEL_DIR / "mlp_model.joblib")
s2 = joblib.load(MODEL_DIR / "scaler.joblib")
assert (m2.predict(s2.transform(X_test)) == final_model.predict(X_test_s)).all()
print("Reload check passed: saved model reproduces the same predictions.")