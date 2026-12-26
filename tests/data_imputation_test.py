import unittest
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from src.data_preparation.data_description import DataFrameMLData
from src.data_preparation.data_preparation import (
    DataGenerator,
    ExcelDataPreparator,
    Rate,
)
from src.data_preparation.dataset_description import DatasetDescriptor
from src.imputation import (
    Imputer,
    KnnImputer,
    KnnSampler,
    KNNxKDEImputer,
    LinearImputer,
    RandomForestImputer,
)
from src.utils import do_imputation, do_plot_results
from tests.testutils import prepare_data_from_dataset, prepare_generated_data


class TestImputation(unittest.TestCase):
    dataset_results: dict[Imputer, tuple[pd.DataFrame, float | None]]
    generated_results: dict[Imputer, tuple[pd.DataFrame, float | None]]
    prep_dataset: DataFrameMLData
    prep_gen: DataFrameMLData
    act_dataset: pd.Series
    act_gen: pd.Series
    preparator: ExcelDataPreparator
    missing_values: int | Rate
    generator: DataGenerator
    imputers: dict[Literal["dataset"] | Literal["generated"], list[Imputer]]

    @classmethod
    def setUpClass(cls):
        def setup_imputers(prepared_data: DataFrameMLData) -> list[Imputer]:
            return [
                KnnSampler(
                    ml_data=prepared_data,
                    lower_percentiles=[5],
                    upper_percentiles=[95],
                    compute_bounds=True,
                ),
                KnnImputer(ml_data=prepared_data),
                LinearImputer(ml_data=prepared_data),
                RandomForestImputer(ml_data=prepared_data),
                KNNxKDEImputer(ml_data=prepared_data),
            ]

        cls.prep_dataset, cls.act_dataset, cls.preparator, cls.missing_values = (
            prepare_data_from_dataset()
        )
        cls.prep_gen, cls.act_gen, cls.generator = prepare_generated_data()
        cls.imputers = {
            "dataset": setup_imputers(cls.prep_dataset),
            "generated": setup_imputers(cls.prep_gen),
        }

        cls.dataset_results = {}
        cls.generated_results = {}

    def test_data_preparation(self):
        with self.subTest(source="dataset"):
            self.assertEqual(self.act_dataset.isnull().sum(), 0)
            self.assertGreater(self.prep_dataset.df.isnull().sum().sum(), 0)
        with self.subTest(source="generated"):
            self.assertEqual(self.act_gen.isnull().sum(), 0)
            self.assertGreater(self.prep_gen.df.isnull().sum().sum(), 0)

    def test_impute_with_dataset_data(self):
        for imputer in self.imputers["dataset"]:
            with self.subTest(source=imputer.__class__.__name__):
                imputer.fit()
                results = imputer.execute()
                self.dataset_results[imputer] = results, None
                self.assertEqual(len(results), len(self.prep_dataset.df))
                self.assertFalse(results["Y"].isna().any())
                self.assertTrue(np.isfinite(results["Y"].to_numpy()).all())

    def test_impute_with_generated_data(self):
        for imputer in self.imputers["generated"]:
            with self.subTest(source=imputer.__class__.__name__):
                imputer.fit()
                results = imputer.execute()
                self.generated_results[imputer] = results, None
                self.assertEqual(len(results), len(self.prep_gen.df))
                self.assertFalse(results["Y"].isna().any())
                self.assertTrue(np.isfinite(results["Y"].to_numpy()).all())

    def test_plot_results(self):
        with self.subTest(source="plot dataset"):
            do_plot_results(
                results=self.dataset_results,
                missing_values=self.missing_values,
                data=self.prep_dataset,
                actual_values=self.act_dataset,
                block=False,
            )
        with self.subTest(source="plot generated"):
            do_plot_results(
                results=self.generated_results,
                missing_values=self.missing_values,
                data=self.prep_gen,
                actual_values=self.act_gen,
                block=False,
            )


class TestMultipleImputation(unittest.TestCase):
    prep_gen: DataFrameMLData
    act_gen: pd.Series
    generator: DataGenerator

    @classmethod
    def setUpClass(cls):
        cls.prep_gen, cls.act_gen, cls.generator = prepare_generated_data()

    def test_multiple_imputation_knn_sampler(self):
        nb_iterations = 5
        sampler = KnnSampler(
            ml_data=self.prep_gen,
            lower_percentiles=[5],
            upper_percentiles=[95],
            compute_bounds=True,
        )
        results = do_imputation(sampler, iterations=nb_iterations)
        # Each stochastic iteration must produce a distinct completed dataframe.
        set_result = {
            (tuple(map(tuple, df.values)), tuple(map(tuple, df.columns)))
            for df, _ in results[sampler]
        }
        self.assertEqual(nb_iterations, len(set_result))

    def test_multiple_imputation_deterministic(self):
        nb_iterations = 5
        imputer = KnnImputer(ml_data=self.prep_gen)
        results = do_imputation(imputer, iterations=nb_iterations)
        set_result = {
            (tuple(map(tuple, df.values)), tuple(map(tuple, df.columns)))
            for df, _ in results[imputer]
        }
        self.assertEqual(1, len(set_result))


def test_knnxkde_rejects_invalid_random_state():
    prepared, _actual, _generator = prepare_generated_data()
    imputer = KNNxKDEImputer(ml_data=prepared)
    imputer.fit()
    with pytest.raises(ValueError, match=r"random_state.*non-negative integer"):
        imputer.execute(random_state=True)


def test_knnxkde_handles_non_default_dataframe_index():
    """Positional sample indices must not be interpreted as index labels."""
    df = pd.DataFrame(
        {
            "X": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "Y": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, np.nan, 8.0],
        },
        index=[10, 11, 12, 13, 14, 15, 16, 17],
    )
    imputer = KNNxKDEImputer(DataFrameMLData(df, DatasetDescriptor("X", "Y")))
    imputer.fit()
    result = imputer.execute(random_state=7)
    assert list(result.index) == list(df.index)
    assert not result["Y"].isna().any()
    np.testing.assert_allclose(
        result.loc[[10, 11, 13, 14, 15, 17], "Y"].to_numpy(),
        [1.0, 2.0, 4.0, 5.0, 6.0, 8.0],
    )


def test_knnxkde_seeded_execution_is_reproducible():
    prepared, _actual, _generator = prepare_generated_data()
    first = KNNxKDEImputer(prepared)
    second = KNNxKDEImputer(prepared)
    first.fit()
    second.fit()
    pd.testing.assert_frame_equal(first.execute(42), second.execute(42))
    assert not first.execute(42).equals(first.execute(43))
