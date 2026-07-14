# Data loading, preprocessing, and exploration utilities

import pandas as pd
from matplotlib import pyplot as plt
from sklearn.preprocessing import LabelEncoder

DRUG_MAP = {"drugA": 0, "drugB": 1, "drugC": 2, "drugX": 3, "drugY": 4}


def load_data(path):
    """
    Load the dataset from a CSV file.
    Args:
        path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    return pd.read_csv(path)


def see_data_info(df):
    """
    Display basic information about the DataFrame.
    Args:
        df (pd.DataFrame): The DataFrame to display information for.
    """
    print("\nData Head:")
    print(df.head())
    print("Data Information:")
    print(df.info())
    print("\nData Description:")
    print(df.describe())
    print("\nMissing Values:")
    print(df.isnull().sum())


def preprocess_data(df):
    """
    Preprocess the DataFrame by encoding categorical variables.
    Args:
        df (pd.DataFrame): The DataFrame to preprocess.
    Returns:
        pd.DataFrame: The preprocessed DataFrame.
    """
    label_encoder = LabelEncoder()
    df["Sex"] = label_encoder.fit_transform(df["Sex"])
    df["BP"] = label_encoder.fit_transform(df["BP"])
    df["Cholesterol"] = label_encoder.fit_transform(df["Cholesterol"])
    df["Drug_num"] = df["Drug"].map(DRUG_MAP)
    return df


def get_correlation_with_target(df, target_col="Drug_num", rel_col=None):
    """
    Compute the correlation of each input variable with the target variable.
    Args:
        df (pd.DataFrame): The (numeric-encoded) DataFrame.
        target_col (str): The name of the target column.
        rel_col (str): The name of the column to exclude from correlation computation.
    Returns:
        pd.Series: Correlation of each feature with the target, sorted by
            absolute strength in descending order.
    """
    correlations = df.drop(rel_col, axis=1).corr(numeric_only=True)[target_col]
    return correlations


def plot_drug_category_counts(df):
    """
    Plot the counts of each drug category.
    Args:
        df (pd.DataFrame): The DataFrame containing a 'Drug' column.
    """
    category_counts = df["Drug"].value_counts()

    plt.bar(category_counts.index, category_counts.values)
    plt.xlabel("Drug")
    plt.ylabel("Count")
    plt.title("Counts of Each Drug Category")
    plt.xticks(rotation=45)
    plt.show()
