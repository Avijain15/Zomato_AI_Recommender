from __future__ import annotations

from typing import Optional

import pandas as pd
from datasets import load_dataset

from .config import DATASET_NAME


def load_zomato_dataset(limit_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Load the Zomato restaurant dataset from Hugging Face as a pandas DataFrame.

    Parameters
    ----------
    limit_rows:
        If provided, return only the first `limit_rows` rows. This is useful for
        tests and local development.

    Returns
    -------
    pd.DataFrame
        The loaded dataset.
    """
    dataset = load_dataset(DATASET_NAME, split="train")
    df = dataset.to_pandas()

    if limit_rows is not None:
        df = df.head(limit_rows)

    if df.empty:
        raise ValueError("Loaded Zomato dataset is empty.")

    return df

