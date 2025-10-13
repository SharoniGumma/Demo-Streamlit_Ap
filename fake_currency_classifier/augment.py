from __future__ import annotations

import numpy as np
import pandas as pd


def _rng(random_state: int | None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):  # type: ignore[unreachable]
        return random_state
    return np.random.default_rng(seed=random_state)


def add_jitter_to_numeric_frame(
    frame: pd.DataFrame,
    *,
    sigma: float = 0.02,
    probability: float = 0.5,
    exclude_columns: list[str] | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Add element-wise Gaussian noise to numeric columns with a per-cell probability.
    Non-numeric columns and excluded columns are returned unchanged.
    """
    if sigma <= 0 or probability <= 0:
        return frame.copy()

    rng = _rng(random_state)
    numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
    if exclude_columns:
        numeric_cols = [c for c in numeric_cols if c not in set(exclude_columns)]

    if not numeric_cols:
        return frame.copy()

    result = frame.copy()
    mask = rng.random((len(frame), len(numeric_cols))) < probability
    noise = rng.normal(loc=0.0, scale=sigma, size=(len(frame), len(numeric_cols)))
    result.loc[:, numeric_cols] = result.loc[:, numeric_cols].to_numpy(copy=True) + noise * mask
    return result


essentially_zero = 1e-12

def random_feature_dropout(
    frame: pd.DataFrame,
    *,
    drop_probability: float = 0.05,
    exclude_columns: list[str] | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Randomly set individual numeric cells to zero with a given probability.
    """
    if drop_probability <= 0:
        return frame.copy()

    rng = _rng(random_state)
    numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
    if exclude_columns:
        numeric_cols = [c for c in numeric_cols if c not in set(exclude_columns)]

    if not numeric_cols:
        return frame.copy()

    result = frame.copy()
    mask = rng.random((len(frame), len(numeric_cols))) < drop_probability
    values = result.loc[:, numeric_cols].to_numpy(copy=True)
    values[mask] = 0.0
    result.loc[:, numeric_cols] = values
    return result


def augment_dataframe(
    frame: pd.DataFrame,
    labels: pd.Series,
    *,
    n_augments: int = 0,
    jitter_sigma: float = 0.02,
    jitter_probability: float = 0.5,
    dropout_probability: float = 0.0,
    label_column: str | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Create additional augmented copies of the data and concatenate to the original.
    Augmentations include Gaussian jitter and random feature dropout on numeric columns.
    """
    if n_augments <= 0:
        return frame.copy(), labels.copy()

    rng = _rng(random_state)
    excludes = [label_column] if label_column else []

    frames: list[pd.DataFrame] = [frame]
    labels_list: list[pd.Series] = [labels]

    for i in range(n_augments):
        seed = int(rng.integers(0, 2**32 - 1))
        augmented = add_jitter_to_numeric_frame(
            frame,
            sigma=jitter_sigma,
            probability=jitter_probability,
            exclude_columns=excludes,
            random_state=seed,
        )
        if dropout_probability > essentially_zero:
            augmented = random_feature_dropout(
                augmented,
                drop_probability=dropout_probability,
                exclude_columns=excludes,
                random_state=seed + 1,
            )
        frames.append(augmented)
        labels_list.append(labels)

    X_aug = pd.concat(frames, axis=0, ignore_index=True)
    y_aug = pd.concat(labels_list, axis=0, ignore_index=True)
    return X_aug, y_aug
