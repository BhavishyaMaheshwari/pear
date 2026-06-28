import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score

class PairSignalModel:
    """
    Encapsulates the LightGBM classifier used to generate trading signals.
    Fits a 3-class model (-1: short spread, 0: neutral, 1: long spread)
    mapped internally to classes [0, 1, 2].

    When >80% of test predictions are neutral (class 0), the ML filter
    is bypassed and a pure z-score threshold fallback is used instead.
    """
    def __init__(self, params: dict):
        """
        Args:
            params: LightGBM hyperparameters dict.
        """
        self.params = params
        self.model = None
        self.feature_names = None

    def train(self, features_df: pd.DataFrame, target_series: pd.Series, pair_name: str = ""):
        """
        Trains the LightGBM model on features and target series.
        Uses TimeSeriesSplit (5 folds) for cross-validation and prints metrics.
        Saves the final model to models/lgbm_model.pkl and a pair-specific copy.

        Args:
            features_df: DataFrame of features.
            target_series: Series of target variables (-1, 0, 1).
            pair_name: Identifier for the pair (used for naming models).
        """
        self.feature_names = list(features_df.columns)

        # Map target -1, 0, 1 to 0, 1, 2
        y = target_series.map({-1: 0, 0: 1, 1: 2}).values
        X = features_df.values

        tscv = TimeSeriesSplit(n_splits=5)
        accuracies = []
        f1_scores_list = []

        print(f"\n--- Cross-Validation for {pair_name or 'Pair'} ---")
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Skip if only one class present in training fold (unlikely but safe)
            if len(np.unique(y_train)) < 2:
                continue

            fold_model = lgb.LGBMClassifier(**self.params)
            fold_model.fit(X_train, y_train)

            val_preds = fold_model.predict(X_val)
            acc = accuracy_score(y_val, val_preds)
            f1 = f1_score(y_val, val_preds, average='weighted', zero_division=0)

            accuracies.append(acc)
            f1_scores_list.append(f1)
            print(f"Fold {fold+1}: Accuracy = {acc:.4f}, Weighted F1 = {f1:.4f}")

        if accuracies:
            print(f"Average CV Accuracy: {np.mean(accuracies):.4f}")
            print(f"Average CV F1: {np.mean(f1_scores_list):.4f}")
        else:
            print("CV could not be performed due to insufficient classes in split folds.")

        # Train final model on all training data
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X, y)

        # Save model to disk
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model, "models/lgbm_model.pkl")

        if pair_name:
            safe_pair_name = pair_name.replace("/", "_").replace(".", "_").replace(" ", "_")
            pair_model_path = f"models/lgbm_model_{safe_pair_name}.pkl"
            joblib.dump(self.model, pair_model_path)
            print(f"Model saved to {pair_model_path} and models/lgbm_model.pkl")

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Predicts probabilities for each class.

        Args:
            features_df: DataFrame of features.

        Returns:
            Array of shape (n_samples, 3) with class probabilities.
        """
        if self.model is None:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(features_df.values)

    def get_signal(self, features_df: pd.DataFrame) -> pd.Series:
        """
        Generates predictions mapped back to the original target scale (-1, 0, 1).
        Prints the class distribution of predictions. If >80% of predictions are
        neutral (class 0), falls back to a pure z-score threshold signal using the
        'zscore' feature column.

        Args:
            features_df: DataFrame of features (must include 'zscore' column for fallback).

        Returns:
            Series of signal values {-1, 0, 1}.
        """
        if self.model is None:
            raise ValueError("Model is not trained yet.")

        preds = self.model.predict(features_df.values)
        # Map 0, 1, 2 back to -1, 0, 1
        preds_mapped = pd.Series(preds, index=features_df.index).map({0: -1, 1: 0, 2: 1})

        # Print class distribution
        total = len(preds_mapped)
        n_short = (preds_mapped == -1).sum()
        n_neutral = (preds_mapped == 0).sum()
        n_long = (preds_mapped == 1).sum()
        neutral_pct = n_neutral / total * 100 if total > 0 else 0

        print(f"Signal distribution -> Short: {n_short} ({n_short/total*100:.1f}%), "
              f"Neutral: {n_neutral} ({neutral_pct:.1f}%), "
              f"Long: {n_long} ({n_long/total*100:.1f}%)")

        # If >80% neutral, bypass ML and use zscore threshold fallback
        if neutral_pct > 80.0 and 'zscore' in features_df.columns:
            print("WARNING: >80% neutral predictions. Bypassing ML filter — using z-score threshold fallback.")
            zscore_col = features_df['zscore']
            fallback_signal = pd.Series(0, index=features_df.index, dtype=int)
            fallback_signal[zscore_col > 0] = -1   # z-score high → short spread
            fallback_signal[zscore_col < 0] = 1    # z-score low → long spread
            preds_mapped = fallback_signal

            n_short = (preds_mapped == -1).sum()
            n_neutral = (preds_mapped == 0).sum()
            n_long = (preds_mapped == 1).sum()
            print(f"Fallback signal distribution -> Short: {n_short}, Neutral: {n_neutral}, Long: {n_long}")

        return preds_mapped

    def feature_importance(self) -> pd.DataFrame:
        """
        Computes and prints the top 10 features by gain importance.

        Returns:
            DataFrame with Feature and Importance columns sorted descending.
        """
        if self.model is None:
            raise ValueError("Model is not trained yet.")

        importances = self.model.booster_.feature_importance(importance_type='gain')
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        print("\n--- Top 10 Feature Importances (Gain) ---")
        for idx, row in importance_df.head(10).iterrows():
            print(f"{row['Feature']:<25}: {row['Importance']:.4f}")
        print("----------------------------------------\n")

        return importance_df
