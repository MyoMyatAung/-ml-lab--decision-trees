# Decision tree training, evaluation, and visualization utilities

from matplotlib import pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics

import config


def train_model(X_train, y_train, criterion=config.TREE_CRITERION, max_depth=config.TREE_MAX_DEPTH):
    """
    Train a Decision Tree Classifier on the training data.
    Args:
        X_train (pd.DataFrame): The training features.
        y_train (pd.Series): The training target variable.
        criterion (str): The function to measure the quality of a split.
        max_depth (int): The maximum depth of the tree.
    Returns:
        DecisionTreeClassifier: The trained Decision Tree model.
    """
    drug_tree = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth)
    drug_tree.fit(X_train, y_train)
    return drug_tree


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model on the test data and print evaluation metrics.
    Args:
        model (DecisionTreeClassifier): The trained Decision Tree model.
        X_test (pd.DataFrame): The test features.
        y_test (pd.Series): The test target variable.
    """
    y_pred = model.predict(X_test)
    print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:", metrics.confusion_matrix(y_test, y_pred))
    print("\nClassification Report:", metrics.classification_report(y_test, y_pred))


def display_tree_plot(X, model):
    """
    Plot the trained Decision Tree.
    Args:
        X (pd.DataFrame): The feature set used to train the model (for feature names).
        model (DecisionTreeClassifier): The trained Decision Tree model.
    """
    plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True)
    plt.show()
