import pandas as pd


def load_dataset(data_path):
    df = pd.read_csv(data_path)
    df["datetime"] = pd.to_datetime(df["datetime"])

    return df


def prepare_data(df):
    target = "failure_within_24h"

    # Remove target and future-derived information
    x = df.drop(
        columns=[
            target,
            "datetime",
            "next_failure_datetime",
            "hours_until_next_failure"
        ],
        errors="ignore"
    )

    y = df[target]

    # Remove raw maintenance timestamps
    maintenance_columns = [
        col for col in x.columns
        if col.startswith("last_maintenance_")
    ]

    x = x.drop(columns=maintenance_columns)

    # Convert machine model into numerical columns
    x = pd.get_dummies(x, columns=["model"], dtype=int)

    # Chronological train-test split
    split_date = df["datetime"].quantile(0.8)
    train_end = split_date - pd.Timedelta(hours=24)
    data_end = df["datetime"].max() - pd.Timedelta(hours=24)

    train_mask = df["datetime"] < train_end
    test_mask = (
        (df["datetime"] >= split_date) &
        (df["datetime"] <= data_end)
    )

    x_train = x.loc[train_mask]
    x_test = x.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    return x_train, x_test, y_train, y_test