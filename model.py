"""
Random Forest from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impurity
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    # TODO: score how mixed the labels are; 0 for a pure set, larger for more mixed sets.
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts = True)
    p = counts / len(labels)
    entropy = - np.sum(p * np.log(p))
    return float(entropy)

# Step 2 - split_dataset
import numpy as np

def split_dataset(features, labels, feature_index, threshold):
    # TODO: partition rows into left (feature <= threshold) and right (feature > threshold)
    left_features, left_labels = [], []
    right_features, right_labels = [], []
    n_samples = features.shape[0]
    for i in range (n_samples):
        if features[i][feature_index] <= threshold:
            left_features.append(features[i])
            left_labels.append(labels[i])
        else:
            right_features.append(features[i])
            right_labels.append(labels[i])
    left_features = np.asarray(left_features)
    left_labels = np.asarray(left_labels)
    right_features = np.asarray(right_features)
    right_labels = np.asarray(right_labels)
    return left_features, left_labels, right_features, right_labels

# Step 3 - split_score
def split_score(parent_labels, left_labels, right_labels):
    # TODO: return a score where higher means the children are purer than the parent.
    n_par, n_left, n_right = len(parent_labels), len(left_labels), len(right_labels)
    if n_par == 0 or n_left == 0 or n_right == 0:
        return 0.0
    score_par = impurity(parent_labels)
    score_left = impurity(left_labels)
    score_right = impurity(right_labels)
    gain = score_par - (n_left/n_par)*score_left - (n_right/n_par)*score_right
    return gain

# Step 4 - best_split
import numpy as np

def best_split(features, labels, feature_indices):
    # TODO: search feature_indices for the (feature, threshold) that best improves purity.
    feature_index, threshold, score = None, None, 0.0
    for indices in feature_indices:
        cur = np.unique(features[:, indices])
        check_threshold = []
        if len(cur) == 1:
            check_threshold.append(cur[0])
        n = len(cur)
        for i in range (1, n):
            check_threshold.append((cur[i] + cur[i - 1])/2)
        for th in check_threshold:
            _, left_labels, _, right_labels = split_dataset(features, labels, indices, th)
            cur_score = split_score(labels, left_labels, right_labels)
            if score < cur_score:
                score = cur_score
                feature_index = indices
                threshold = th 
    return {'feature_index': feature_index, 'threshold': threshold, 'score': score}

# Step 5 - should_stop
def should_stop(labels, depth, max_depth, min_samples_split):
    """Return True if this node should become a leaf instead of splitting further."""
    # TODO: decide whether to stop growing based on purity, depth, and size...
    n = len(labels)
    if max_depth is None:
        max_depth = np.inf
    if n < min_samples_split or depth >= max_depth:
        return True 
    unique_val = np.unique(labels)
    if len(unique_val) <= 1:
        return True 
    return False

# Step 6 - leaf_prediction
def leaf_prediction(labels):
    # TODO: choose a single class label to output for a leaf given the labels that reached it
    labels = np.asarray(labels)
    unique_val, counts = np.unique(labels, return_counts = True)
    return int(unique_val[np.argmax(counts)])

# Step 7 - build_tree
def build_tree(features, labels, max_depth=10, min_samples_split=2, feature_subset=None, depth=0):
    # TODO: recursively grow a decision tree, returning a nested dict of leaf/internal nodes.
    if should_stop(labels, depth, max_depth, min_samples_split):
        return {'leaf':True, 'prediction': leaf_prediction(labels)}
    n_features = features.shape[1]
    if feature_subset is None:
        feature_subset = [i for i in range (n_features)]
    best_splits = best_split(features, labels, feature_subset)
    if best_splits['feature_index'] is None:
        return {'leaf': True, 'prediction': leaf_prediction(labels)}
        
    left_features, left_labels, right_features, right_labels = split_dataset(features, labels, best_splits['feature_index'], best_splits['threshold'])
    return {'leaf': False, 
            'feature_index': best_splits['feature_index'],
            'threshold': best_splits['threshold'],
            'left': build_tree(left_features, left_labels, max_depth, min_samples_split, feature_subset, depth + 1),
            'right': build_tree(right_features, right_labels, max_depth, min_samples_split, feature_subset, depth + 1)}

# Step 8 - predict_example_tree
def predict_example_tree(tree, example):
    # TODO: walk the example down the fitted tree until you reach a leaf, then return its prediction.
    if tree['leaf'] == True:
        return tree['prediction']
    if example[tree['feature_index']] <= tree['threshold']:
        return predict_example_tree(tree['left'], example)
    else:
        return predict_example_tree(tree['right'], example)

# Step 9 - predict_tree
def predict_tree(tree, features):
    """Predict class labels for every row of `features` using a fitted decision tree.

    tree: dict returned by build_tree
    features: np.ndarray of shape (n, d)
    returns: np.ndarray of shape (n,) with integer class labels
    """
    # TODO: return predicted class for each row of features using the fitted tree.
    n = features.shape[0]
    predictans = np.zeros(n, dtype=int)
    for i in range (n):
        predictans[i] = predict_example_tree(tree, features[i])
    return predictans

# Step 10 - bootstrap_sample
def bootstrap_sample(features, labels, rng):
    # TODO: draw a bootstrap sample of rows (with replacement) using rng.
    n_samples = features.shape[0]
    indices = rng.choice(n_samples, size=n_samples, replace=True)
    return features[indices], labels[indices]

# Step 11 - feature_subset
import numpy as np

def feature_subset(num_features, num_to_pick, rng):
    # TODO: return num_to_pick distinct random feature indices from range(num_features) using rng.
    ans = rng.choice(num_features, size=num_to_pick, replace=False)
    return np.asarray(ans, dtype=int)

# Step 12 - train_forest
import numpy as np

def train_forest(features, labels, num_trees=10, max_depth=10, min_samples_split=2, num_features_per_split=None, random_state=0):
    # TODO: grow num_trees decision trees on bootstrap samples with random feature subsets.
    rng = np.random.default_rng(random_state)
    n, d = features.shape
    if num_features_per_split is None:
        num_features_per_split = int(max(1, np.round(np.sqrt(d))))
    ans = []
    for _ in range (num_trees):
        features_c, labels_c = bootstrap_sample(features, labels, rng)
        feature_subsets = feature_subset(d, num_features_per_split, rng)
        tree = build_tree(features_c, labels_c, max_depth, min_samples_split, feature_subsets, depth=0)
        ans.append({'tree': tree, 'feature_indices': feature_subsets})
    return ans

# Step 13 - combine_predictions
def combine_predictions(tree_predictions):
    # TODO: aggregate the per-tree predictions of an ensemble into one prediction per example.
    tree_predictions = np.asarray(tree_predictions)
    n_tree, n_samples = tree_predictions.shape
    ans = np.zeros(n_samples, dtype=int)
    for j in range (n_samples):
        cur = tree_predictions[:, j]
        unique_val, counts = np.unique(cur, return_counts = True)
        ans[j] = unique_val[np.argmax(counts)]
    return ans

# Step 14 - predict_forest
def predict_forest(forest, features):
    # TODO: predict classes for a dataset using the whole trained forest.
    tree_predictions = []
    for dic in forest:
        tree_predictions.append(predict_tree(dic['tree'], features))
    return combine_predictions(tree_predictions)

# Step 15 - accuracy
def accuracy(predictions, labels):
    # TODO: compute the fraction of entries where predictions equals labels
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    c = np.where(predictions == labels, 1, 0)
    return np.mean(c)

