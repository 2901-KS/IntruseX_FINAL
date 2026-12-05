"""On-demand model-agnostic SHAP and LIME for the active sklearn attack detector."""
from __future__ import annotations
import numpy as np

class TabularXAI:
    def __init__(self, model, prep, imputer, scaler, feature_names):
        self.model = model
        self.prep = prep
        self.imputer = imputer
        self.scaler = scaler
        self.feature_names = list(feature_names)
        self._background = None

    def _training_background(self):
        if self._background is not None:
            return self._background
        import pandas as pd
        from pathlib import Path
        path = Path("data/raw/dataset_all.csv")
        if not path.exists():
            raise ValueError("Training dataset is required for faithful SHAP/LIME background data")
        df = pd.read_csv(path, usecols=lambda c: c in set(self.feature_names) | {"run_id"})
        train = df[df["run_id"].between(1, 6)][self.feature_names]
        if train.empty:
            raise ValueError("No training-run rows available for XAI background")
        # Deterministic sample from actual training observations only.
        sample = train.sample(n=min(1500, len(train)), random_state=42)
        values = self.scaler.transform(self.imputer.transform(sample)).astype(np.float32)
        self._background = values
        return values

    def explain(self, x, methods):
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != len(self.feature_names):
            raise ValueError("XAI input feature dimension mismatch")
        background = self._training_background()
        output = {}
        if "shap" in methods:
            import shap
            explainer = shap.TreeExplainer(self.model, data=background, feature_perturbation="interventional", model_output="probability")
            values = explainer.shap_values(x)
            # SHAP versions differ: binary classifiers may return list, 2D, or 3D arrays.
            if isinstance(values, list): values = values[1] if len(values) > 1 else values[0]
            values = np.asarray(values)
            if values.ndim == 3: values = values[0, :, -1]
            else: values = values.reshape(-1)
            output["shap"] = {"method": "SHAP TreeExplainer", "values": values.astype(float).tolist(),
                              "base_value": float(np.asarray(explainer.expected_value).reshape(-1)[-1]),
                              "features": self.feature_names}
        if "lime" in methods:
            try:
                from lime.lime_tabular import LimeTabularExplainer
                explainer = LimeTabularExplainer(background, feature_names=self.feature_names,
                    class_names=["normal", "attack"], mode="classification", discretize_continuous=False,
                    random_state=42, sample_around_instance=True)
                explanation = explainer.explain_instance(x[0], self.model.predict_proba,
                    num_features=len(self.feature_names), num_samples=3000, labels=(1,))
                local_weights = explanation.as_list(label=1)
                score = float(explanation.score)
                method = "LIME Tabular local surrogate (lime package)"
            except ImportError:
                # Faithful LIME-style fallback: perturb the instance, weight samples
                # by an exponential locality kernel, and fit a weighted linear surrogate.
                from sklearn.linear_model import Ridge
                rng = np.random.default_rng(42)
                scales = np.maximum(np.std(background, axis=0), 1e-3)
                perturb = x + rng.normal(0.0, 0.75, size=(3000, len(self.feature_names))) * scales
                probs = self.model.predict_proba(perturb)[:, 1]
                distances = np.sqrt(np.mean(((perturb - x) / scales) ** 2, axis=1))
                weights = np.exp(-(distances ** 2) / (0.75 ** 2))
                surrogate = Ridge(alpha=1.0).fit((perturb - x) / scales, probs, sample_weight=weights)
                local_weights = [(name, float(value)) for name, value in zip(self.feature_names, surrogate.coef_)]
                local_weights.sort(key=lambda item: abs(item[1]), reverse=True)
                pred = surrogate.predict((perturb - x) / scales)
                wmean = np.average(probs, weights=weights)
                ss_res = np.sum(weights * (probs - pred) ** 2)
                ss_tot = np.sum(weights * (probs - wmean) ** 2)
                score = float(1.0 - ss_res / max(ss_tot, 1e-12))
                method = "LIME-compatible weighted local linear surrogate (built-in fallback)"
            output["lime"] = {"method": method, "local_weights": local_weights,
                              "score": score, "features": self.feature_names}
        return output
