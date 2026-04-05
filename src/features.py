import pandas as pd


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window: int = 5
) -> pd.DataFrame:
    """
    Add rolling mean and rolling std features per engine.
    """
    df = df.copy()
    df = df.sort_values(["unit_number", "time_in_cycles"])

    for col in sensor_cols:
        df[f"{col}_roll_mean_{window}"] = (
            df.groupby("unit_number")[col]
            .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        )
        df[f"{col}_roll_std_{window}"] = (
            df.groupby("unit_number")[col]
            .transform(lambda x: x.rolling(window=window, min_periods=1).std())
        )

    return df


def add_lag_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    lag: int = 1
) -> pd.DataFrame:
    """
    Add lagged sensor features per engine.
    """
    df = df.copy()
    df = df.sort_values(["unit_number", "time_in_cycles"])

    for col in sensor_cols:
        df[f"{col}_lag_{lag}"] = df.groupby("unit_number")[col].shift(lag)

    return df