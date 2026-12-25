from typing import cast

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.data_preparation.data_description import DataFrameMLData
from src.imputation import Imputer
from src.imputation.imputer import validate_random_state
from src.imputation.knnxkde import KNNxKDE, KNNxKdeMetric


class KNNxKDEImputer(Imputer):
    """Impute missing target values using kNNxKDE sampling.

    The implementation adds a sequential index column to the data matrix, resulting in a matrix with the following column order:
        - Column 0: Sequential index
        - Column 1: Input feature (X)
        - Column 2: Target feature (Y)

    This ordering is critical: TARGET_COL_IDX = 2 refers to the target column in the [Index, X, Y] matrix.
    The index column participates in distance calculations and affects neighbor selection, preserving the original kNNxKDE algorithm behavior from the research paper.
    Because the sequential index is not scaled while X and Y are MinMax-scaled to
    [0, 1], its variance grows with the number of rows and increasingly dominates
    neighbor distances on large datasets.

    Execution randomness is controlled via ``execute(random_state=...)``; the
    supplied seed drives both donor/KDE sampling and the final draw per cell.
    """

    TARGET_COL_IDX = 2  # Index of target column in [Index, X, Y] matrix

    def __init__(
        self,
        ml_data: DataFrameMLData,
        h: float = 0.03,
        tau: float = 0.02,
        metric: KNNxKdeMetric = "nan_std_eucl",
    ) -> None:
        super().__init__(ml_data=ml_data)
        self.descriptor = ml_data.dataset_descriptor
        self.knnxkde = KNNxKDE(h=h, tau=tau, metric=metric)

    def fit(self) -> None:
        """Fit KNNxKDE imputer - no pre-fitting required for this implementation."""
        pass

    def _execute(self, random_state: int | None = None) -> pd.DataFrame:
        """Execute KNNxKDE imputation with scaling and sampling.

        Parameters
        ----------
        random_state : int | None
            Seed for donor/KDE sampling and the final per-cell draw.
            None leaves both stages nondeterministic.

        Returns
        -------
        pd.DataFrame
            DataFrame with missing target values imputed via KNNxKDE sampling.

        Raises
        ------
        ValueError
            If ``random_state`` is invalid.
        """
        random_state = validate_random_state(random_state)
        df = self.ml_data.df
        input_col = self.descriptor.input_column
        target_col = self.descriptor.target_column
        target_pos = cast(int, df.columns.get_loc(target_col))

        scaler = MinMaxScaler()
        df[[input_col, target_col]] = scaler.fit_transform(df[[input_col, target_col]])

        index_values = np.arange(len(df)).reshape(-1, 1)
        data_matrix = np.column_stack(
            [
                index_values,
                df[input_col].to_numpy(),
                df[target_col].to_numpy(),
            ]
        )
        samples = self.knnxkde.impute_samples(data_matrix, random_state=random_state)

        if not samples:
            df[[input_col, target_col]] = scaler.inverse_transform(
                df[[input_col, target_col]]
            )
            return df

        rng = np.random.default_rng(random_state)
        for (row_idx, col_idx), draws in samples.items():
            if col_idx == self.TARGET_COL_IDX and len(draws) > 0:
                # row_idx is positional (from data_matrix built with np.arange),
                # so use .iloc to avoid interpreting it as an index label.
                df.iloc[row_idx, target_pos] = rng.choice(draws)

        df[[input_col, target_col]] = scaler.inverse_transform(
            df[[input_col, target_col]]
        )

        return df
