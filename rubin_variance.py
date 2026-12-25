import numpy as np
import pandas as pd

from src.data_preparation.data_preparation import DataGenerator, Mcar, Rate
from src.imputation.knnsampler import KnnSampler
from src.utils import do_imputation


def rubin_variance(
    imputed_dfs: list[pd.DataFrame],
) -> tuple[float, float, float]:
    """Combine Rubin's within- and between-imputation variances (m >= 2).

    Returns ``(W, B, T)`` where ``T = W + (1 + 1/m) * B``. Degrees of freedom,
    confidence intervals and effect sizes are intentionally not computed here;
    see Rubin (1987) and Barnard & Rubin (1999) for inference with small m.
    """
    m = len(imputed_dfs)
    if m < 2:
        raise ValueError(f"rubin_variance requires at least 2 imputations, got {m}")
    # Calculate the mean and variance for each dataset
    means = np.zeros(m)
    variances = np.zeros(m)
    for i, imputed_df in enumerate(imputed_dfs):
        means[i] = imputed_df.Y.mean()
        variances[i] = imputed_df["Y"].var(ddof=1)

    # Within-imputation variance (mean of within-imputation variances)
    W = np.mean(variances)

    # Between-imputation variance
    B = (1 / (m - 1)) * np.sum((means - np.mean(means)) ** 2)

    # Total variance
    T = W + ((1 + 1 / m) * B)

    return float(W), float(B), float(T)


def main() -> None:
    generator = DataGenerator(
        linear_interpolation_ratio=1,
        sample_size=100,
        missing_generator=Mcar(Rate(0.1), random_state=7),
        geometry_type="linear",
        random_state=7,
    )
    data = generator.prepare_data()
    sampler = KnnSampler(
        ml_data=data, lower_percentiles=[5], upper_percentiles=[95], compute_bounds=True
    )
    imputation_results = do_imputation(sampler, iterations=5, random_state=42)[sampler]
    resulted_dataframes = [df for df, _ in imputation_results]

    w, b, total_variance = rubin_variance(resulted_dataframes)
    print("Within-imputation variance: ", w)
    print("Between-imputation variance: ", b)
    print("total variance : ", total_variance)

    for i, imputed_df in enumerate(resulted_dataframes):
        print(f"Description for Imputation {i + 1}:")
        print(imputed_df.describe())
        print("mode:\n", imputed_df.mode().iloc[0])
        print("median", imputed_df.median())


if __name__ == "__main__":
    main()
