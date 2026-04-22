import os
from datetime import datetime

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             precision_score, recall_score,
                             f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_preprocess(filepath="data/telecom_churn.csv", random_state=42):
    """Task 1: Load and preprocess the Petra Telecom dataset."""
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df['churned']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def define_models():
    """Task 2: Define 6 model configurations wrapped in Pipelines."""
    models = {
        'Dummy': Pipeline([
            ('scaler', 'passthrough'),
            ('model', DummyClassifier(strategy='most_frequent'))
        ]),
        'LR_default': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'LR_balanced': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        'DT_depth5': Pipeline([
            ('scaler', 'passthrough'),
            ('model', DecisionTreeClassifier(max_depth=5, random_state=42))
        ]),
        'RF_default': Pipeline([
            ('scaler', 'passthrough'),
            ('model', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
        ]),
        'RF_balanced': Pipeline([
            ('scaler', 'passthrough'),
            ('model', RandomForestClassifier(n_estimators=100, max_depth=10, 
                                             class_weight='balanced', random_state=42))
        ])
    }
    return models


def run_cv_comparison(models, X, y, n_splits=5, random_state=42):
    """Task 3: Run 5-fold stratified cross-validation on all models."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    for name, pipeline in models.items():
        metrics = {'acc': [], 'pre': [], 'rec': [], 'f1': [], 'pr_auc': []}
        
        for train_idx, val_idx in skf.split(X, y):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
            
            pipeline.fit(X_fold_train, y_fold_train)
            y_pred = pipeline.predict(X_fold_val)
            # Use predict_proba for PR-AUC (probability of positive class)
            y_proba = pipeline.predict_proba(X_fold_val)[:, 1]
            
            metrics['acc'].append(accuracy_score(y_fold_val, y_pred))
            metrics['pre'].append(precision_score(y_fold_val, y_pred, zero_division=0))
            metrics['rec'].append(recall_score(y_fold_val, y_pred, zero_division=0))
            metrics['f1'].append(f1_score(y_fold_val, y_pred, zero_division=0))
            metrics['pr_auc'].append(average_precision_score(y_fold_val, y_proba))
            
        results.append({
            'model': name,
            'accuracy_mean': np.mean(metrics['acc']), 'accuracy_std': np.std(metrics['acc']),
            'precision_mean': np.mean(metrics['pre']), 'precision_std': np.std(metrics['pre']),
            'recall_mean': np.mean(metrics['rec']), 'recall_std': np.std(metrics['rec']),
            'f1_mean': np.mean(metrics['f1']), 'f1_std': np.std(metrics['f1']),
            'pr_auc_mean': np.mean(metrics['pr_auc']), 'pr_auc_std': np.std(metrics['pr_auc'])
        })
        
    return pd.DataFrame(results)


def save_comparison_table(results_df, output_path="results/comparison_table.csv"):
    """Task 4: Save the comparison table to CSV."""
    results_df.to_csv(output_path, index=False)


def plot_pr_curves_top3(models, X_test, y_test, output_path="results/pr_curves.png"):
    """Task 5: Plot PR curves for top 3 models by test set PR-AUC."""
    scores = {}
    for name, pipeline in models.items():
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        scores[name] = average_precision_score(y_test, y_proba)
    
    top_3 = sorted(scores, key=scores.get, reverse=True)[:3]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in top_3:
        PrecisionRecallDisplay.from_estimator(models[name], X_test, y_test, ax=ax, name=name)
    
    ax.set_title('Precision-Recall Curves - Top 3 Models')
    plt.savefig(output_path)
    plt.close()


def plot_calibration_top3(models, X_test, y_test, output_path="results/calibration.png"):
    """Task 6: Plot calibration curves for top 3 models."""
    scores = {}
    for name, pipeline in models.items():
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        scores[name] = average_precision_score(y_test, y_proba)
    
    top_3 = sorted(scores, key=scores.get, reverse=True)[:3]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in top_3:
        CalibrationDisplay.from_estimator(models[name], X_test, y_test, n_bins=10, ax=ax, name=name)
        
    ax.set_title('Calibration Curves - Top 3 Models')
    plt.savefig(output_path)
    plt.close()


def save_best_model(best_model, output_path="results/best_model.joblib"):
    """Task 7: Persist the best model."""
    dump(best_model, output_path)


def log_experiment(results_df, output_path="results/experiment_log.csv"):
    """Task 8: Log experiment results with timestamps."""
    log_df = results_df[['model', 'accuracy_mean', 'precision_mean', 
                         'recall_mean', 'f1_mean', 'pr_auc_mean']].copy()
    log_df.columns = ['model_name', 'accuracy', 'precision', 'recall', 'f1', 'pr_auc']
    log_df['timestamp'] = datetime.now().isoformat()
    log_df.to_csv(output_path, index=False)


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test, y_test,
                                     feature_names, min_diff=0.15):
    """Task 9: Find test sample where RF and LR probabilities differ most."""
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    diffs = np.abs(rf_probs - lr_probs)
    
    max_idx = np.argmax(diffs)
    if diffs[max_idx] < min_diff:
        return None

    return {
        'sample_idx': int(max_idx),
        'feature_values': X_test.iloc[max_idx].to_dict(),
        'rf_proba': float(rf_probs[max_idx]),
        'lr_proba': float(lr_probs[max_idx]),
        'prob_diff': float(diffs[max_idx]),
        'true_label': int(y_test.iloc[max_idx])
    }


def main():
    """Orchestrate all 9 integration tasks."""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    result = load_and_preprocess()
    if not result:
        print("load_and_preprocess not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Data: {len(X_train)} train, {len(X_test)} test, "
          f"churn rate: {y_train.mean():.2%}")

    # Task 2: Define models
    models = define_models()
    if not models:
        print("define_models not implemented. Exiting.")
        return
    print(f"\n{len(models)} model configurations defined: {list(models.keys())}")

    # Task 3: Cross-validation comparison
    results_df = run_cv_comparison(models, X_train, y_train)
    if results_df is None:
        print("run_cv_comparison not implemented. Exiting.")
        return
    print("\n=== Model Comparison Table (5-fold CV) ===")
    print(results_df.to_string(index=False))

    # Task 4: Save comparison table
    save_comparison_table(results_df)

    # Fit all models on full training set for plots + persistence
    fitted_models = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    # Task 5: PR curves (top 3)
    plot_pr_curves_top3(fitted_models, X_test, y_test)

    # Task 6: Calibration plot (top 3)
    plot_calibration_top3(fitted_models, X_test, y_test)

    # Task 7: Save best model
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    print(f"\nBest model by PR-AUC: {best_name}")
    save_best_model(fitted_models[best_name])

    # Task 8: Experiment log
    log_experiment(results_df)

    # Task 9: Tree-vs-linear disagreement
    rf_pipeline = fitted_models["RF_default"]
    lr_pipeline = fitted_models["LR_default"]
    disagreement = find_tree_vs_linear_disagreement(
        rf_pipeline, lr_pipeline, X_test, y_test, NUMERIC_FEATURES
    )
    if disagreement:
        print(f"\n--- Tree-vs-linear disagreement (sample idx={disagreement['sample_idx']}) ---")
        print(f"  RF P(churn=1)={disagreement['rf_proba']:.3f}  "
              f"LR P(churn=1)={disagreement['lr_proba']:.3f}")
        print(f"  |diff| = {disagreement['prob_diff']:.3f}   "
              f"true label = {disagreement['true_label']}")

        # Structural Explanation for Task 9:
        # Trees can isolate specific regions of feature space via splits (threshold effects).
        # For example, if a customer has tenure < 6 months AND num_support_calls > 3,
        # risk may jump non-linearly—a pattern the linear model must smear across a global coefficient.
        explanation = (
            "The tree model identifies a specific threshold or interaction (e.g., high support calls "
            "paired with low tenure) that triggers a sharp jump in churn risk. The linear model, "
            "constrained by additive coefficients, cannot capture this localized 'cliff' in probability."
        )

        # Save disagreement analysis to markdown
        md_lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {disagreement['sample_idx']}",
            f"- **True label:** {disagreement['true_label']}",
            f"- **RF predicted P(churn=1):** {disagreement['rf_proba']:.4f}",
            f"- **LR predicted P(churn=1):** {disagreement['lr_proba']:.4f}",
            f"- **Probability difference:** {disagreement['prob_diff']:.4f}",
            "",
            "## Feature Values",
            "",
        ]
        for feat, val in disagreement["feature_values"].items():
            md_lines.append(f"- **{feat}:** {val}")
        md_lines.extend([
            "",
            "## Structural Explanation",
            "",
            explanation,
            "",
        ])
        with open("results/tree_vs_linear_disagreement.md", "w") as f:
            f.write("\n".join(md_lines))
        print("  Saved to results/tree_vs_linear_disagreement.md")

    print("\n--- All results saved to results/ ---")


if __name__ == "__main__":
    main()