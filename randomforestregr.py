from decregrtree import RegressionTree
# import pandas as pd
import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed

class RandomForest:
    def __init__(self, n_estimators=100, max_depth = None, min_sample_split=2, max_features = None,random_state = None, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_sample_split = min_sample_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.n_jobs = n_jobs
        self.feature_indices = []
        self.oob_score_ = None

    def _get_max_features(self, n_features):
        if self.max_features is None: return n_features
        elif self.max_features == 'sqrt': return max(1, int(np.sqrt(n_features)))
        elif self.max_features == 'log2': return max(1,int(np.log2(n_features)))
        elif isinstance(self.max_features, float) and 0 < self.max_features <= 1:
            return max(1, min(n_features, int(self.max_features * n_features)))
        else:
            return n_features
        
    def _train_single_tree(self, X, y, n_samples, max_feats):
        """Окрема функція для навчання одного дерева (виконується в паралельному процесі)"""
        indices = np.random.choice(n_samples, n_samples, replace=True)
        X_boot, y_boot = X[indices], y[indices]
        
        tree = RegressionTree(max_depth=self.max_depth, min_sample_split=self.min_sample_split)
        tree.train(X_boot, y_boot, max_features=max_feats)
        
        # Для OOB ми маємо знати, які індекси були використані
        return tree, indices
        
    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.float64]):
        n_samples, n_features = X.shape
        max_feats = self._get_max_features(n_features)
        
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # Паралельний запуск навчання дерев
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self._train_single_tree)(X, y, n_samples, max_feats) 
            for _ in range(self.n_estimators)
        )
        
        # Розпаковуємо результати
        self.trees = [res[0] for res in results]
        all_indices = [res[1] for res in results]

        # Розрахунок OOB Score (після паралельного навчання)
        oob_predictions = np.full((n_samples, self.n_estimators), np.nan)
        for i, indices in enumerate(all_indices):
            oob_indices = np.array(list(set(range(n_samples)) - set(indices)))
            if len(oob_indices) > 0:
                oob_predictions[oob_indices, i] = self.trees[i].predict(X[oob_indices])
        
        self._calculate_oob_score(y, oob_predictions)

    def _calculate_oob_score(self, y, oob_predictions):
        final_oob_preds = np.nanmean(oob_predictions, axis=1)
        
        mask = ~np.isnan(final_oob_preds)
        mse_oob = np.mean((y[mask] - final_oob_preds[mask])**2)
        self.oob_score_ = np.sqrt(mse_oob)

    def predict(self, X:npt.NDArray[np.float64]):
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(predictions, axis=0)