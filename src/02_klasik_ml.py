import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")

BASE_DIR = r"C:\Users\sanco\Desktop\Liman_Doluluk_MASATIv2"
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CSV_PATH = os.path.join(OUT_DIR, "dataset_metadata.csv")

FEATURE_COLS = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "gray_mean", "gray_std",
    "edge_mean", "edge_std",
    "blue_dom_ratio", "bright_ratio", "dark_ratio",
    "max_grid_std", "std_of_grid_means",
]

SHORT_LABELS = ["Bos (0)", "Tek Gemi (1)", "Yogun (2+)"]


def compute_metrics(name: str, y_true, y_pred, val_f1: float, extra: dict = None) -> dict:
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_Macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall_Macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_Macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_Weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Val_F1_Macro": val_f1,
    }
    if extra:
        row.update(extra)
    return row


def main():
    df = pd.read_csv(CSV_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["occupancy_class"].values
    X_val = val_df[FEATURE_COLS].values
    y_val = val_df["occupancy_class"].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["occupancy_class"].values

    # Yalnizca egitim setine fit edilen StandardScaler (veri sizintisini onler)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    configs = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
            {"C": [0.1, 1.0, 5.0, 10.0]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(class_weight="balanced_subsample", random_state=42, n_jobs=-1),
            {
                "n_estimators": [200, 400],
                "max_depth": [12, 18, None],
                "min_samples_leaf": [1, 3],
            },
        ),
        (
            "SVM (RBF)",
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
            {"C": [1.0, 5.0, 15.0], "gamma": ["scale", 0.1]},
        ),
        (
            "KNN (Tuned)",
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [3, 5, 9, 13], "weights": ["uniform", "distance"]},
        ),
    ]

    results = []
    tuning_rows = []
    preds = {}
    best_models = {}
    best_name = None
    best_f1 = -1.0

    for name, base_est, param_grid in configs:
        # 1) Baseline (varsayilan / onceki)
        base_est.fit(X_train_sc, y_train)
        base_test_pred = base_est.predict(X_test_sc)
        base_f1 = f1_score(y_test, base_test_pred, average="macro", zero_division=0)
        base_acc = accuracy_score(y_test, base_test_pred)

        # 2) 5-Fold Stratified GridSearchCV (sadece train uzerinde)
        gs = GridSearchCV(
            estimator=base_est,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train_sc, y_train)
        best_est = gs.best_estimator_
        best_models[name] = best_est

        val_pred = best_est.predict(X_val_sc)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        test_pred = best_est.predict(X_test_sc)
        preds[name] = test_pred

        met = compute_metrics(name, y_test, test_pred, val_f1)
        results.append(met)

        tuning_rows.append({
            "Model": name,
            "Baseline_Acc": base_acc,
            "Baseline_F1_Macro": base_f1,
            "CV5_Best_F1_Macro": gs.best_score_,
            "Tuned_Acc": met["Accuracy"],
            "Tuned_F1_Macro": met["F1_Macro"],
            "Best_Params": str(gs.best_params_),
        })

        print(f"\n=== {name} (GridSearchCV 5-Fold) ===")
        print(f"En Iyi Parametreler: {gs.best_params_} | CV5 F1-Macro: {gs.best_score_:.4f}")
        print(f"Onceki Test F1: {base_f1:.4f} -> Tuned Test F1: {met['F1_Macro']:.4f} | Tuned Acc: {met['Accuracy']:.4f}")
        print(classification_report(y_test, test_pred, target_names=SHORT_LABELS, zero_division=0))

        if met["F1_Macro"] > best_f1:
            best_f1 = met["F1_Macro"]
            best_name = name

    res_df = pd.DataFrame(results)
    res_path = os.path.join(OUT_DIR, "ml_results.csv")
    res_df.to_csv(res_path, index=False, encoding="utf-8-sig")

    tune_df = pd.DataFrame(tuning_rows)
    tune_path = os.path.join(OUT_DIR, "ml_tuning_comparison.csv")
    tune_df.to_csv(tune_path, index=False, encoding="utf-8-sig")
    print(f"\nOptimizasyon tablosu kaydedildi: {tune_path}")

    # Mevcut DL sonuclariyla birlestir (varsa)
    all_path = os.path.join(OUT_DIR, "all_models_comparison.csv")
    if os.path.exists(all_path):
        old_all = pd.read_csv(all_path)
        dl_only = old_all[old_all["Model"].isin(["Custom CNN", "ResNet18 (TL)"])]
        if len(dl_only) > 0:
            new_all = pd.concat([res_df, dl_only], ignore_index=True)
            new_all.to_csv(all_path, index=False, encoding="utf-8-sig")
            print(f"Birlesik tablo guncellendi: {all_path}")

    # Gorsel: En iyi klasik ML Confusion Matrix + Random Forest Oznitelik Onemi
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = confusion_matrix(y_test, preds[best_name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS, ax=axes[0])
    axes[0].set_title(f"En Iyi Klasik ML (Tuned): {best_name}\nTest Confusion Matrix", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Tahmin Edilen Sinif")
    axes[0].set_ylabel("Gercek Sinif")

    rf = best_models["Random Forest"]
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    importances.tail(10).plot(kind="barh", color="#2b6cb0", ax=axes[1])
    axes[1].set_title("Tuned Random Forest - En Onemli 10 Oznitelik", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Onem Skoru (Gini Importance)")

    plt.tight_layout()
    out_fig = os.path.join(OUT_DIR, "05_klasik_ml_sonuclari.png")
    plt.savefig(out_fig, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik guncellendi: {out_fig}")


if __name__ == "__main__":
    main()
