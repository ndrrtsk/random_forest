import pandas as pd
import numpy as np
import numpy.typing as npt
from typing import Tuple, Optional

def mse(y):
    return np.mean((y-np.mean(y))**2)



def b_split(X:npt.NDArray[np.float64],
    y:npt.NDArray[np.float64],max_features:int)->Tuple[Optional[int],Optional[float],float]:
    best_feature, best_thresh, best_mse = None,None, float('inf')
    n_samples, n_feature = X.shape

    feature_indices = np.random.choice(n_feature, max_features, replace=False)

    for feature in feature_indices:
        unique_vals = np.unique(X[:, feature])
        if len(unique_vals) <= 1:
            continue
        if len(unique_vals) > 100:
            thresholds = np.percentile(X[:, feature], np.linspace(0, 100, 100))
        else:
            thresholds = unique_vals[:-1]
        for thresh in thresholds:
            left_bit= X[:,feature]<=thresh
            right_bit= X[:,feature]>thresh
            if len(y[left_bit])== 0 or len(y[right_bit]) == 0:
                continue
            mse_left = mse(y[left_bit])
            mse_right = mse(y[right_bit])
            mse_weighted = (len(y[left_bit])*mse_left+len(y[right_bit])*mse_right)/len(y)
            if mse_weighted<best_mse:
                best_feature, best_thresh, best_mse = feature, thresh, mse_weighted

    return best_feature, best_thresh,best_mse


class Node:
    def __init__(self, feature_:int, threshold_:float, left_subtree_, right_subtree):
        self.feature = feature_
        self.threshold = threshold_
        self.left_subtree = left_subtree_
        self.right_subtree = right_subtree

class RegressionTree:
    def __init__(self, max_depth= 15, min_sample_split = 2):
        self.max_depth = max_depth
        self.min_sample_split = min_sample_split
        self.tree = None

    def fit(self, X:npt.NDArray[np.float64], y:npt.NDArray[np.float64], depth_ = 0,max_features=None):
        if max_features is None:
            max_features = X.shape[1]

        if depth_>=self.max_depth or len(y)<self.min_sample_split or len(set(y))==1:
            return np.mean(y)
        
        feature,thresh, error = b_split(X,y,max_features)
        if feature is None: 
            return np.mean(y)

        left_bitm = X[:,feature]<=thresh
        right_bitm = X[:,feature]>thresh

        left_subtr = self.fit(X[left_bitm],y[left_bitm],depth_+1,max_features)
        right_subtr = self.fit(X[right_bitm], y[right_bitm],depth_+1, max_features)

        return Node(feature, thresh, left_subtr, right_subtr)

    def train(self, X:npt.NDArray[np.float64], y:npt.NDArray[np.float64],max_features=None):
        self.tree = self.fit(X,y,max_features)

    def predict_one(self, x, node):
        if not isinstance (node,Node):
            return node
        if x[node.feature]<=node.threshold:
            return self.predict_one(x, node.left_subtree)
        else:
            return self.predict_one(x, node.right_subtree)
        
    def predict(self, X):
        return np.array([self.predict_one(sample, self.tree) for sample in X])
    
