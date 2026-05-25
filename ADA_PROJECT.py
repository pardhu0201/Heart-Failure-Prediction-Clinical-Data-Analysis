# ADA PROJECT
# Bathula Pardhu (S20230030370)
# Nalla Lakshmi Gnana Sheshendhra (S20230030396)

from __future__ import annotations

import math
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans


from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset"

CSV_PATH = DATASET / "heart_failure_clinical_records_dataset.csv"
XLSX_PATH = DATASET / "heart_failure_clinical_records_dataset.xlsx"
TXT_PATH = DATASET / "Heart failure data"

TARGET = "DEATH_EVENT"
TIME_COL = "time"
CONTINUOUS_COLS = [
    "age",
    "creatinine_phosphokinase",
    "ejection_fraction",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "time",
]
BINARY_COLS = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking",
    TARGET,
]


def section(title: str, description: str) -> None:
    print("\n")
    print(title.upper())
    print(description)
def print_table(title: str, df: pd.DataFrame, rows: int = 10, decimals: int = 4) -> None:
    print(f"\n{title}")
    print(df.head(rows).round(decimals).to_string(index=False))
def excel_col_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch.upper()) - ord("A") + 1)
    return index - 1
def parse_xlsx_without_openpyxl(path: Path) -> pd.DataFrame:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as zf:
        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for item in root.findall("a:si", ns):
                shared_strings.append("".join(node.text or "" for node in item.iterfind(".//a:t", ns)))

        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall(".//a:sheetData/a:row", ns):
            values = {}
            for cell in row.findall("a:c", ns):
                idx = excel_col_to_index(cell.attrib.get("r", "A1"))
                v = cell.find("a:v", ns)
                t = cell.attrib.get("t")
                if t == "s" and v is not None:
                    values[idx] = shared_strings[int(v.text)]
                elif t == "inlineStr":
                    values[idx] = "".join(node.text or "" for node in cell.iterfind(".//a:is/a:t", ns))
                else:
                    values[idx] = "" if v is None else v.text
            if values:
                rows.append([values.get(i, "") for i in range(max(values) + 1)])
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass
    return df

def datasets_match_numeric(df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
    if list(df1.columns) != list(df2.columns) or df1.shape != df2.shape:
        return False
    for col in df1.columns:
        a = pd.to_numeric(df1[col], errors="coerce")
        b = pd.to_numeric(df2[col], errors="coerce")
        if not np.allclose(a.values, b.values, equal_nan=True):
            return False
    return True

def cohens_d(a: pd.Series, b: pd.Series) -> float:
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    pooled = math.sqrt((((n1 - 1) * s1**2) + ((n2 - 1) * s2**2)) / (n1 + n2 - 2))
    return 0.0 if pooled == 0 else float((a.mean() - b.mean()) / pooled)

def show_data_overview(df: pd.DataFrame, xlsx_df: pd.DataFrame, metadata: str) -> None:
    section(
        "Dataset overview",
        "summarizes the structure of the dataset.", )
    print(f"rows: {len(df)}")
    print(f"columns: {len(df.columns)}")
    print(f"mortality rate: {df[TARGET].mean() * 100:.2f}%")
    print_table("First five rows", df, rows=5)

def show_descriptive_statistics(df: pd.DataFrame) -> None:
    section(
        "Descriptive statistics",
        "summaries show the center, spread, shape, and unusual skewness of each continuous clinical variable.",
    )
    desc = df[CONTINUOUS_COLS].describe().T
    desc["skewness"] = [stats.skew(df[c]) for c in CONTINUOUS_COLS]
    desc["kurtosis"] = [stats.kurtosis(df[c]) for c in CONTINUOUS_COLS]
    print_table("continuous variable summary", desc.reset_index().rename(columns={"index": "variable"}), rows=20)

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    axes = axes.flatten()
    for i, col in enumerate(CONTINUOUS_COLS):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#4c72b0")
        axes[i].set_title(f"Distribution of {col}")
    axes[-1].axis("off")
    fig.suptitle("Distribution plots for continuous variables", fontsize=16)
    plt.tight_layout()
    plt.show()

def show_multivariate_relationships(df: pd.DataFrame) -> None:
    section(
        "Multivariate relationships",
        "correlation analysis shows how the clinical variables move together and how strongly they relate to mortality.",
    )
    corr = df.corr(numeric_only=True)
    print_table("correlation with death event", corr[[TARGET]].sort_values(TARGET, ascending=False).reset_index(), rows=20)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("correlation heatmap")
    plt.tight_layout()
    plt.show()

def show_group_differences(df: pd.DataFrame) -> None:
    section(
        "Group differences by mortality",
        "compares survivors and non-survivors to identify variables with strongest statistical separation and effect size.",
    )
    surv = df[df[TARGET] == 0]
    death = df[df[TARGET] == 1]

    continuous_rows = []
    for col in CONTINUOUS_COLS:
        _, welch_p = stats.ttest_ind(surv[col], death[col], equal_var=False)
        _, mann_p = stats.mannwhitneyu(surv[col], death[col], alternative="two-sided")
        continuous_rows.append(
            {
                "variable": col,
                "survivor_mean": surv[col].mean(),
                "death_mean": death[col].mean(),
                "welch_p": welch_p,
                "mannwhitney_p": mann_p,
                "cohens_d": cohens_d(surv[col], death[col]),
            }
        )
    continuous_df = pd.DataFrame(continuous_rows).sort_values("welch_p")
    print_table("continuous variables ranked by group separation", continuous_df, rows=6)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes = axes.flatten()
    for i, col in enumerate(CONTINUOUS_COLS[:-1]):
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, legend=False, palette=["#55a868", "#c44e52"], ax=axes[i])
        axes[i].set_title(f"{col} by mortality")
    fig.suptitle("outcome-wise boxplots", fontsize=16)
    plt.tight_layout()
    plt.show()
def show_regression_analysis(df: pd.DataFrame) -> None:
    section(
        "Regression for follow-up time",
        "treats follow-up time as a continuous outcome and studies how baseline variables explain variation in duration.",
    )
    predictors = [c for c in df.columns if c not in [TARGET, TIME_COL]]
    X = df[predictors]
    y = df[TIME_COL]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    model = LinearRegression().fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    residuals = y_test - test_pred
    _, shapiro_p = stats.shapiro(residuals)
    print(f"train R-squared: {r2_score(y_train, train_pred):.4f}")
    print(f"test R-squared: {r2_score(y_test, test_pred):.4f}")
    print(f"train RMSE: {math.sqrt(mean_squared_error(y_train, train_pred)):.4f}")
    print(f"test RMSE: {math.sqrt(mean_squared_error(y_test, test_pred)):.4f}")
    print(f"residual normality p-value: {shapiro_p:.4f}")

    coef_df = pd.DataFrame({"variable": predictors, "coefficient": model.coef_}).sort_values(
        "coefficient", key=lambda s: s.abs(), ascending=False)
    print_table("important regression coefficients", coef_df, rows=8)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(test_pred, residuals, alpha=0.75, color="#1f77b4")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_title("residuals vs fitted")
    axes[0].set_xlabel("predicted time")
    axes[0].set_ylabel("residual")
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title("normal Q-Q plot")
    plt.tight_layout()
    plt.show()

def show_latent_structure(df: pd.DataFrame) -> pd.DataFrame:
    section(
        "Latent structure with principal components and factors",
        "methods compress the continuous variables into a smaller number of hidden dimensions while preserving major structure.",
    )
    x = df[CONTINUOUS_COLS].astype(float)
    x_scaled = StandardScaler().fit_transform(x)
    pca = PCA()
    pcs = pca.fit_transform(x_scaled)
    explained = pca.explained_variance_ratio_
    print("explained variance by components:")
    for i, value in enumerate(explained, start=1):
        print(f"Component {i}: {value:.4f}")
    print(f"cmulative variance of first two components: {np.sum(explained[:2]):.4f}")

    pca_loadings = pd.DataFrame(
        pca.components_.T,
        index=CONTINUOUS_COLS,
        columns=[f"Component_{i}" for i in range(1, len(CONTINUOUS_COLS) + 1)],
    )
    print_table("principal component loadings", pca_loadings.reset_index().rename(columns={"index": "variable"}), rows=7)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(1, len(explained) + 1), explained, color="#4c72b0")
    ax.plot(range(1, len(explained) + 1), np.cumsum(explained), marker="o", color="#dd8452")
    ax.set_title("scree plot")
    ax.set_xlabel("component")
    ax.set_ylabel("explained variance ratio")
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(pcs[:, 0], pcs[:, 1], c=df[TARGET], cmap="coolwarm", alpha=0.75)
    for i, feature in enumerate(CONTINUOUS_COLS):
        ax.arrow(0, 0, pca.components_[0, i] * 4, pca.components_[1, i] * 4, color="black", head_width=0.08)
        ax.text(pca.components_[0, i] * 4.2, pca.components_[1, i] * 4.2, feature, fontsize=9)
    ax.set_title("component biplot")
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(*scatter.legend_elements(), title="Death")
    plt.tight_layout()
    plt.show()

    fa = FactorAnalysis(n_components=2, random_state=42)
    factor_scores = fa.fit_transform(x_scaled)
    factor_loadings = pd.DataFrame(fa.components_.T, index=CONTINUOUS_COLS, columns=["Factor_1", "Factor_2"])
    print_table("Factor loadings", factor_loadings.reset_index().rename(columns={"index": "variable"}), rows=7)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(factor_loadings, annot=True, cmap="vlag", center=0, fmt=".2f", ax=ax)
    ax.set_title("factor loadings heatmap")
    plt.tight_layout()
    plt.show()

    latent_df = pd.DataFrame(factor_scores, columns=["Factor_1", "Factor_2"])
    latent_model = LogisticRegression(max_iter=500).fit(latent_df, df[TARGET])
    latent_auc = roc_auc_score(df[TARGET], latent_model.predict_proba(latent_df)[:, 1])
    print(f"\nmortality discrimination using only latent factors, ROC-AUC: {latent_auc:.4f}")

    return latent_df
def show_classification_and_discrimination(df: pd.DataFrame, latent_df: pd.DataFrame) -> None:
    section(
        "Discrimination and predictive classification",
        "models try to separate survivors from non-survivors and reveal which variables carry the strongest predictive signal.",
    )
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))]),
        "Linear Discriminant Analysis": Pipeline([("scale", StandardScaler()), ("model", LinearDiscriminantAnalysis())]),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=4, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),}
    rows = []
    best_name = None
    best_score = -np.inf
    best_model = None
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"], return_estimator=True)
        auc = float(np.mean(scores["test_roc_auc"]))
        rows.append(
            {"model": name,
                "accuracy_mean": np.mean(scores["test_accuracy"]),
                "f1_mean": np.mean(scores["test_f1"]),
                "roc_auc_mean": auc,} )
        if auc > best_score:
            best_score = auc
            best_name = name
            best_model = scores["estimator"][-1]
    model_df = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)
    print_table("Model comparison", model_df, rows=4)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    best_model.fit(X_train, y_train)
    preds = best_model.predict(X_test)
    probs = best_model.predict_proba(X_test)[:, 1]
    print(f"\nBest model: {best_name}")
    print(f"test accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"test ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    inner = best_model.named_steps["model"] if hasattr(best_model, "named_steps") else best_model
    if hasattr(inner, "coef_"):
        importance = pd.DataFrame({"variable": X.columns, "importance": np.ravel(inner.coef_)}).sort_values(
            "importance", key=lambda s: s.abs(), ascending=False)
    else:
        importance = pd.DataFrame({"variable": X.columns, "importance": inner.feature_importances_}).sort_values(
            "importance", ascending=False
        )
    print_table("influential predictors..", importance, rows=8)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0])
    axes[0].set_title("Confusion matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("actual")
    for name, model in models.items():
        model.fit(X_train, y_train)
        curve_probs = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, curve_probs)
        axes[1].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_auc_score(y_test, curve_probs):.3f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_title("ROC curves")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    latent_model = LogisticRegression(max_iter=500).fit(latent_df, y)
    latent_auc = roc_auc_score(y, latent_model.predict_proba(latent_df)[:, 1])
    print(f"\nUsing only latent factors, mortality ROC-AUC is {latent_auc:.4f}.")
def show_patient_segments(df: pd.DataFrame) -> None:
    section(
        "Patient segments from clustering",
        "Clustering is an extra data science step that reveals subgroups with different clinical profiles and mortality burden.",
    )
    x_scaled = StandardScaler().fit_transform(df.drop(columns=[TARGET]))
    labels = KMeans(n_clusters=3, n_init=20, random_state=42).fit_predict(x_scaled)
    cluster_df = df.copy()
    cluster_df["cluster"] = labels

    summary = (
        cluster_df.groupby("cluster")[CONTINUOUS_COLS + [TARGET]]
        .mean()
        .sort_values(TARGET, ascending=False)
        .reset_index()
    )
    print_table("Cluster profiles", summary, rows=3)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=cluster_df, x="cluster", hue=TARGET, palette="Set2", ax=ax)
    ax.set_title("outcome distribution across clusters")
    plt.tight_layout()
    plt.show()
def main() -> None:
    sns.set_theme(style="whitegrid")
    csv_df = pd.read_csv(CSV_PATH)
    xlsx_df = parse_xlsx_without_openpyxl(XLSX_PATH)
    metadata = TXT_PATH.read_text(encoding="utf-8", errors="ignore")
    csv_df.columns = [str(c).strip() for c in csv_df.columns]
    xlsx_df.columns = [str(c).strip() for c in xlsx_df.columns]
    xlsx_df = xlsx_df[csv_df.columns]
    show_data_overview(csv_df, xlsx_df, metadata)
    show_descriptive_statistics(csv_df)
    show_multivariate_relationships(csv_df)
    show_group_differences(csv_df)
    show_regression_analysis(csv_df)
    latent_df = show_latent_structure(csv_df)
    show_classification_and_discrimination(csv_df, latent_df)
    show_patient_segments(csv_df)
    print("\n")

if __name__ == "__main__":
    main()