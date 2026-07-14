# Decision Trees

# Objectives
# After completing this lab, you will be able to:
# - Develop a classification model using Decision Trees Algorithm
# - Apply Decision Tree classification on a real world dataset

from sklearn.model_selection import train_test_split

import config
from data_utils import (
    load_data,
    see_data_info,
    preprocess_data,
    get_correlation_with_target,
    plot_drug_category_counts,
)
from model_utils import train_model, evaluate_model, display_tree_plot


def main():
    # Load the dataset
    df = load_data(config.DATA_PATH)

    # See data information
    # see_data_info(df)

    # Data Preprocessing
    df = preprocess_data(df)

    # See data information after preprocessing
    # see_data_info(df)

    # Correlation of input variables with the target
    # print("\nCorrelation with Drug (target):")
    # print(get_correlation_with_target(df, target_col=config.TARGET_NUM_COL, rel_col=config.TARGET_COL))

    # plot_drug_category_counts(df)

    # Modeling
    X = df.drop([config.TARGET_COL, config.TARGET_NUM_COL], axis=1)
    y = df[config.TARGET_COL]

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    # Create a Decision Tree Classifier
    drug_tree = train_model(X_train, y_train)

    see_data_info(df)

    # Evaluation - Predicting the response for test dataset
    evaluate_model(drug_tree, X_test, y_test)

    display_tree_plot(X, drug_tree)


if __name__ == "__main__":
    main()
