import pandas as pd


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Remaining Useful Life (RUL) column.
    """
    max_cycles = df.groupby("unit_number")["time_in_cycles"].max().reset_index()
    max_cycles.columns = ["unit_number", "max_cycle"]

    df = df.merge(max_cycles, on="unit_number", how="left")
    df["RUL"] = df["max_cycle"] - df["time_in_cycles"]
    df.drop(columns=["max_cycle"], inplace=True)

    return df


def add_failure_label(df: pd.DataFrame, threshold: int = 30) -> pd.DataFrame:
    """
    Add binary target column: 1 if failure is within threshold cycles.
    """
    df = df.copy()
    df["failure_soon"] = (df["RUL"] <= threshold).astype(int)
    return df