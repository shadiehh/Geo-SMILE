"""models.py -- black-box candidates for Stage 1 of the model-selection benchmark.

The roster and the name-dispatch structure mirror hull/model_factory.py, but the
objectives differ deliberately. Hull models crime *counts* and so uses Poisson losses
with a log1p/expm1 target wrapper; both city targets (log_trip_demand, log_price) are
already continuous log-scale quantities, where a Poisson objective would be wrong. So
every model here uses squared error, and the neural/kernel families standardise the
target instead of log-transforming it again.

None of these are hyperparameter-tuned. They are comparable-capacity baselines for
screening, not an attempt at each family's best achievable accuracy.

GeoSMILE only ever calls .predict(), so any of these can be explained downstream.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from xgboost import XGBRegressor

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

MODEL_NAMES = ("linear", "xgboost", "lightgbm", "catboost", "rf", "gp", "svr",
               "ann", "cnn", "mlp", "transformer", "dl")
FAMILY = {
    "linear": "Linear",
    "xgboost": "Tree ensemble", "lightgbm": "Tree ensemble", "catboost": "Tree ensemble",
    "rf": "Tree ensemble",
    "gp": "Kernel", "svr": "Kernel",
    "ann": "Neural", "cnn": "Neural", "mlp": "Neural", "transformer": "Neural", "dl": "Neural",
}
LABEL = {
    "linear": "Linear regression",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "rf": "Random forest",
    "gp": "Gaussian process", "svr": "SVR",
    "ann": "ANN", "cnn": "CNN", "mlp": "MLP", "transformer": "Transformer", "dl": "Keras (deep)",
}
NEURAL_KERAS = ("ann", "cnn", "transformer", "dl")


# Exact GP inference is O(n^3) in time and keeps several (n, n, n_hyperparams) arrays alive
# during hyperparameter optimisation, so the cap is set by memory, not runtime. 1,000 is
# what fits alongside everything else on a 3.8 GB machine; raise it where RAM allows.
GP_MAX_TRAIN = 1000


def _scaled(estimator) -> Pipeline:
    """Standardise X, and standardise y during fitting (inverted on predict)."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler())),
    ])


class SubsampleFit(BaseEstimator, RegressorMixin):
    """Fits the wrapped estimator on at most `max_train` rows, predicting on all.

    Needed for the Gaussian process, whose exact inference forms an n x n kernel matrix:
    at Seattle's 16,581 rows that is ~2 GB and an O(n^3) solve. Subsampling keeps the
    family in the comparison honestly rather than dropping it; `subsampled_` records
    that it happened so the reported row can be footnoted.
    """

    def __init__(self, estimator, max_train: int = GP_MAX_TRAIN, seed: int = 42):
        self.estimator = estimator
        self.max_train = max_train
        self.seed = seed

    def fit(self, X, y):
        from sklearn.base import clone

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.subsampled_ = len(X) > self.max_train
        if self.subsampled_:
            idx = np.random.default_rng(self.seed).choice(len(X), self.max_train, replace=False)
            X, y = X[idx], y[idx]
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X, dtype=float))


class KerasRegressor(BaseEstimator, RegressorMixin):
    """Minimal Keras wrapper exposing the sklearn fit/predict contract.

    `kind` selects the architecture. CNN and Transformer treat the feature vector as a
    length-n_features sequence of 1-d tokens, which is the usual way to apply them to
    tabular data -- included because the comparison table calls for them, not because a
    convolution over unordered tabular columns is expected to win.
    """

    def __init__(self, kind: str = "ann", seed: int = 42, epochs: int = 300, batch_size: int = 32):
        self.kind = kind
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size

    def _build(self, n_features: int):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.keras.utils.set_random_seed(self.seed)
        inputs = keras.Input(shape=(n_features,))

        if self.kind == "ann":
            h = layers.Dense(64, activation="relu")(inputs)
            h = layers.Dense(32, activation="relu")(h)
        elif self.kind == "dl":
            h = layers.Dense(128, activation="relu")(inputs)
            h = layers.Dropout(0.1, seed=self.seed)(h)
            h = layers.Dense(64, activation="relu")(h)
            h = layers.Dropout(0.1, seed=self.seed)(h)
            h = layers.Dense(32, activation="relu")(h)
        elif self.kind == "cnn":
            h = layers.Reshape((n_features, 1))(inputs)
            h = layers.Conv1D(32, 2, padding="same", activation="relu")(h)
            h = layers.Conv1D(32, 2, padding="same", activation="relu")(h)
            h = layers.GlobalAveragePooling1D()(h)
            h = layers.Dense(32, activation="relu")(h)
        elif self.kind == "transformer":
            tokens = layers.Reshape((n_features, 1))(inputs)
            tokens = layers.Dense(32)(tokens)
            attended = layers.MultiHeadAttention(num_heads=2, key_dim=16)(tokens, tokens)
            tokens = layers.LayerNormalization()(layers.Add()([tokens, attended]))
            ff = layers.Dense(32, activation="relu")(tokens)
            tokens = layers.LayerNormalization()(layers.Add()([tokens, ff]))
            h = layers.GlobalAveragePooling1D()(tokens)
        else:
            raise ValueError(f"Unknown Keras architecture {self.kind!r}")

        outputs = layers.Dense(1)(h)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return model

    def fit(self, X, y):
        from tensorflow import keras

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.model_ = self._build(X.shape[1])
        self.model_.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            validation_split=0.2,
            callbacks=[keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)],
        )
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float), verbose=0).ravel()


def make_model(model_name: str, seed: int = 42, n_jobs: int = -1):
    if model_name == "linear":
        # Ordinary least squares on the same design matrix: the floor every other
        # family has to beat, and the row Li reports first in his own comparison.
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    if model_name == "xgboost":
        # Matches the published Chicago configuration ("Ziqi Li-style XGBoost").
        return XGBRegressor(
            n_estimators=500, max_depth=4, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85,
            objective="reg:squarederror", random_state=seed, n_jobs=n_jobs,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            objective="regression", n_estimators=500, learning_rate=0.04, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
    if model_name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            loss_function="RMSE", iterations=500, learning_rate=0.04, depth=5,
            l2_leaf_reg=2.0, subsample=0.85, bootstrap_type="Bernoulli",
            random_seed=seed, thread_count=n_jobs, verbose=False, allow_writing_files=False,
        )
    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=1,
                                     random_state=seed, n_jobs=n_jobs)
    if model_name == "gp":
        kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0)
        return _scaled(SubsampleFit(
            GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=seed),
            max_train=GP_MAX_TRAIN, seed=seed,
        ))
    if model_name == "svr":
        return _scaled(SVR(kernel="rbf", C=10.0, epsilon=0.1))
    if model_name == "mlp":
        return _scaled(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                                    early_stopping=True, random_state=seed))
    if model_name in NEURAL_KERAS:
        return _scaled(KerasRegressor(kind=model_name, seed=seed))
    raise ValueError(f"Unknown model_name {model_name!r}; expected one of {MODEL_NAMES}")


def fit_model(model_name: str, model, X_train, y_train, X_val=None, y_val=None):
    """Absorbs per-library fit() signature differences (early stopping for boosters)."""
    if model_name == "xgboost" and X_val is not None:
        model.set_params(early_stopping_rounds=50)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif model_name == "lightgbm" and X_val is not None:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
    elif model_name == "catboost" and X_val is not None:
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
    else:
        model.fit(X_train, y_train)
    return model


def black_box_splits(X, y, seed: int = 42):
    """80/20 train/test, with a validation slice carved from train for early stopping.

    The one split used everywhere a black box is trained -- benchmark Stage 1, Stage 2,
    and the stability retrains -- so the same model name always means the same model.
    Returns (X_fit, X_val, X_test, y_fit, y_val, y_test).
    """
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.20, random_state=seed)
    return X_fit, X_val, X_te, y_fit, y_val, y_te


def fit_black_box(model_name: str, X, y, seed: int = 42):
    """Construct and fit a candidate on the standard split."""
    X_fit, X_val, _, y_fit, y_val, _ = black_box_splits(X, y, seed)
    return fit_model(model_name, make_model(model_name, seed), X_fit, y_fit, X_val, y_val)
