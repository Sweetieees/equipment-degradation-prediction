from pathlib import Path
import pandas as pd


def load_train_data(filepath: str) -> pd.DataFrame:
    """
    Load NASA turbofan training data and assign column names.
    """
    columns = (
        ["unit_number", "time_in_cycles"]
        + [f"op_setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    
    # Some versions of the file contain extra empty columns at the end
    df = df.iloc[:, :26]
    df.columns = columns
    
    return df


if __name__ == "__main__":
    path = Path("data/raw/train_FD001.txt")
    df = load_train_data(path)
    print(df.head())
    print(df.shape)