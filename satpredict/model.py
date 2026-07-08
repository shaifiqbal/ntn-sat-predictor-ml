"""
The machine-learning model for Week 4.

We train a Random Forest regressor to predict, for a satellite at a
given moment, how many more seconds it will stay visible - its
"remaining visibility time" - from features available at decision time
(elevation, margin, whether it's rising or setting, range, Doppler).

Why a Random Forest? It's a solid, well-understood default for small
tabular problems like this: it handles non-linear relationships without
much tuning, doesn't need feature scaling, and - importantly for
explaining this work - it can report which features it found most
useful (feature importances). It is not a deep neural network, and it
doesn't need to be; matching the model to the size of the problem is
part of doing this honestly.

Once trained, the model gives us a smarter scheduler: instead of
picking the satellite with the best margin RIGHT NOW (Week 3), we pick
the one predicted to stay usable longest, breaking ties by margin.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from satpredict.features import TrainingRow, FEATURE_NAMES


@dataclass
class TrainedModel:
    regressor: RandomForestRegressor
    mae_seconds: float          # mean absolute error on held-out test data
    baseline_mae_seconds: float  # error of a naive "always predict the mean" guess
    feature_importances: dict


def train_model(rows: list[TrainingRow], random_state: int = 42) -> TrainedModel:
    """
    Train and evaluate the model on a set of TrainingRows.

    We split the data into train and test sets, fit on train, and report
    error on test - so the quoted accuracy is on data the model never saw
    during training. We also compute a naive baseline (always predicting
    the average remaining time) so the model's error can be judged
    against "doing nothing clever".
    """
    if len(rows) < 20:
        raise ValueError(
            f"Need at least 20 training rows to split sensibly, got {len(rows)}"
        )

    X = np.array([r.features() for r in rows])
    y = np.array([r.remaining_seconds for r in rows])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )

    regressor = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
    )
    regressor.fit(X_train, y_train)

    predictions = regressor.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    # Naive baseline: always predict the mean of the training labels
    baseline_prediction = np.full_like(y_test, y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline_prediction)

    importances = {
        name: round(float(imp), 4)
        for name, imp in zip(FEATURE_NAMES, regressor.feature_importances_)
    }

    return TrainedModel(
        regressor=regressor,
        mae_seconds=round(float(mae), 2),
        baseline_mae_seconds=round(float(baseline_mae), 2),
        feature_importances=importances,
    )


def predict_remaining_seconds(model: TrainedModel, row: TrainingRow) -> float:
    """Predict remaining visibility seconds for a single satellite-moment."""
    X = np.array([row.features()])
    return float(model.regressor.predict(X)[0])
