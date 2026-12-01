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

# Step 4 - best_split (not yet solved)
# TODO: implement

# Step 5 - should_stop (not yet solved)
# TODO: implement

# Step 6 - leaf_prediction (not yet solved)
# TODO: implement

# Step 7 - build_tree (not yet solved)
# TODO: implement

# Step 8 - predict_example_tree (not yet solved)
# TODO: implement

# Step 9 - predict_tree (not yet solved)
# TODO: implement

# Step 10 - bootstrap_sample (not yet solved)
# TODO: implement

# Step 11 - feature_subset (not yet solved)
# TODO: implement

# Step 12 - train_forest (not yet solved)
# TODO: implement

# Step 13 - combine_predictions (not yet solved)
# TODO: implement

# Step 14 - predict_forest (not yet solved)
# TODO: implement

# Step 15 - accuracy (not yet solved)
# TODO: implement

