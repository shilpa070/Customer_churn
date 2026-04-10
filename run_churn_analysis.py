"""Run the same analysis as churn_analysis.ipynb; saves figures to ./outputs/."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
DATA_PATH = ROOT / "Telco_Cusomer_Churn.csv"
RANDOM_STATE = 146
ALT_SPLIT_SEED = 42

sns.set_theme(style="whitegrid", context="talk", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)


def main() -> None:
    df_raw = pd.read_csv(DATA_PATH)
    print("Rows:", len(df_raw))
    df_raw["TotalCharges"] = pd.to_numeric(df_raw["TotalCharges"], errors="coerce").fillna(0)
    df_raw["Churn"] = df_raw["Churn"].map({"Yes": 1, "No": 0})
    churn_rate = df_raw["Churn"].mean()
    n_total = len(df_raw)
    n_churn = int(df_raw["Churn"].sum())
    n_stay = n_total - n_churn

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.bar(["Stayed", "Churned"], [1 - churn_rate, churn_rate], color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Share of all customers")
    ax.set_title("What share of customers churn?")
    ax.set_ylim(0, max(1 - churn_rate, churn_rate) * 1.3)
    for i, v in enumerate([1 - churn_rate, churn_rate]):
        ax.text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=13, fontweight="bold")
    ax.axhline(churn_rate, color="#DD8452", linestyle="--", alpha=0.4, linewidth=1)

    ax2 = axes[1]
    sizes = [n_stay, n_churn]
    colors_d = ["#4C72B0", "#DD8452"]
    wedges, texts, autotexts = ax2.pie(
        sizes,
        labels=["Stayed", "Churned"],
        autopct=lambda p: f"{p:.1f}%\n({int(p * n_total / 100):,} customers)",
        colors=colors_d,
        startangle=90,
        explode=(0, 0.04),
        textprops={"fontsize": 11},
    )
    for autot in autotexts:
        autot.set_fontweight("bold")
    ax2.set_title(f"Customer mix (n = {n_total:,})")

    plt.tight_layout()
    fig.savefig(OUT / "01_overall_churn.png", dpi=150)
    plt.close()

    def segment_churn_plot(df: pd.DataFrame, col: str, title: str, fname: str, figsize=(10, 5), rotate: int = 15) -> None:
        g = df.groupby(col)["Churn"].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=False)
        fig, ax = plt.subplots(figsize=figsize)
        sns.barplot(data=g, x=col, y="mean", color="#55A868", ax=ax)
        ax.set_ylabel("Churn rate")
        ax.set_xlabel(title)
        ax.set_title(f"Churn rate by {title}")
        for i, row in g.reset_index(drop=True).iterrows():
            ax.text(i, row["mean"] + 0.01, f"n={int(row['count'])}", ha="center", fontsize=9)
        plt.xticks(rotation=rotate, ha="right")
        plt.tight_layout()
        fig.savefig(OUT / fname, dpi=150)
        plt.close()

    segment_churn_plot(df_raw, "Contract", "contract type", "02_churn_by_contract.png")
    segment_churn_plot(df_raw, "InternetService", "internet product", "03_churn_by_internet.png")
    segment_churn_plot(df_raw, "PaymentMethod", "payment method", "04_churn_by_payment.png", figsize=(11, 5), rotate=20)

    df_raw["TenureBand"] = pd.cut(
        df_raw["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
        include_lowest=True,
    )
    df_raw["MonthlyChargesBand"] = pd.cut(
        df_raw["MonthlyCharges"],
        bins=[0, 45, 65, 85, 200],
        labels=["$0–45", "$45–65", "$65–85", "$85+"],
    )
    seg = df_raw.groupby(["TenureBand", "MonthlyChargesBand"], observed=True)["Churn"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(seg, annot=True, fmt=".0%", cmap="YlOrRd", vmin=0, vmax=1, ax=ax)
    ax.set_title("Churn rate: tenure × monthly charge band")
    plt.tight_layout()
    fig.savefig(OUT / "05_tenure_x_price_heatmap.png", dpi=150)
    plt.close()

    df = df_raw.drop(columns=["customerID", "TenureBand", "MonthlyChargesBand"], errors="ignore").copy()
    y = df["Churn"]
    X = df.drop(columns=["Churn"])
    X["AvgMonthlyToDate"] = np.where(X["tenure"] > 0, X["TotalCharges"] / X["tenure"], X["MonthlyCharges"])
    X["ChargesVsLifetimeAvg"] = X["MonthlyCharges"] - X["AvgMonthlyToDate"]
    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    X["NumYesAddons"] = sum((X[c] == "Yes").astype(int) for c in addon_cols)
    X["IsFiber"] = (X["InternetService"] == "Fiber optic").astype(int)
    X["IsMonthToMonth"] = (X["Contract"] == "Month-to-month").astype(int)
    X["IsElectronicCheck"] = (X["PaymentMethod"] == "Electronic check").astype(int)
    X["TenureGroup"] = pd.cut(X["tenure"], bins=[-1, 6, 24, 48, 200], labels=False).astype(int)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    log_reg = Pipeline(
        [
            ("prep", preprocess),
            ("scale", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(max_iter=8000, C=5, random_state=RANDOM_STATE)),
        ]
    )
    rf_clf = Pipeline(
        [
            ("prep", preprocess),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=12,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lr_cv = cross_val_score(log_reg, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    rf_cv = cross_val_score(rf_clf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"Logistic regression CV accuracy: {lr_cv.mean():.3f} ± {lr_cv.std():.3f}")
    print(f"Random forest CV accuracy:      {rf_cv.mean():.3f} ± {rf_cv.std():.3f}")

    log_reg.fit(X_train, y_train)
    rf_clf.fit(X_train, y_train)

    for name, model in [("Logistic regression", log_reg), ("Random forest", rf_clf)]:
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, proba)
        print(f"\n{name} — holdout accuracy: {acc:.3f} | ROC-AUC: {auc:.3f}")
        print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))

    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.2, random_state=ALT_SPLIT_SEED, stratify=y)
    lr42 = Pipeline(
        [
            ("prep", preprocess),
            ("scale", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(max_iter=8000, C=5, random_state=ALT_SPLIT_SEED)),
        ]
    )
    lr42.fit(X_tr2, y_tr2)
    print(f"\nLogistic regression holdout (random_state={ALT_SPLIT_SEED}): {accuracy_score(y_te2, lr42.predict(X_te2)):.3f}")

    labels_cm = ["Stayed", "Churned"]
    y_pred_lr = log_reg.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_lr)
    n_holdout = cm.sum()
    cm_pct_total = 100.0 * cm / n_holdout
    annot = np.empty(cm.shape, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct_total[i, j]:.1f}% of holdout)"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels_cm,
        yticklabels=labels_cm,
        ax=axes[0],
        cbar=False,
        linewidths=0.5,
        linecolor="white",
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title("Confusion matrix — counts & % of holdout\n(logistic regression)")

    sns.heatmap(
        cm_pct_total,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=labels_cm,
        yticklabels=labels_cm,
        ax=axes[1],
        cbar_kws={"label": "% of holdout"},
        linewidths=0.5,
        linecolor="white",
        vmin=0,
        vmax=100,
    )
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Same matrix — % of test customers\n(each cell = share of all holdout rows)")

    RocCurveDisplay.from_estimator(log_reg, X_test, y_test, ax=axes[2], name="Logistic regression")
    RocCurveDisplay.from_estimator(rf_clf, X_test, y_test, ax=axes[2], name="Random forest")
    axes[2].plot([0, 1], [0, 1], "k--", label="Chance")
    axes[2].set_title("ROC curves (holdout)")
    axes[2].legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT / "06_confusion_roc.png", dpi=150)
    plt.close()

    result = permutation_importance(
        log_reg, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1, scoring="roc_auc"
    )
    imp = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(10, 6))
    imp.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Permutation importance (ROC-AUC)")
    ax.set_xlabel("Mean drop in ROC-AUC when shuffled")
    plt.tight_layout()
    fig.savefig(OUT / "07_permutation_importance.png", dpi=150)
    plt.close()

    print(f"\nFigures saved to {OUT}")


if __name__ == "__main__":
    main()
