import pandas as pd


def rename_cols(X: pd.DataFrame) -> None:
    X.rename(columns={"BedroomAbvGr": "Bedroom", "KitchenAbvGr": "Kitchen"}, inplace=True)
