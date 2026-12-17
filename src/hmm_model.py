import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp

from src.hmm_config import HMM_CONFIG


logger = logging.getLogger(__name__)


# ==================================================
# 1. Gaussian HMM
# ==================================================

class RegimeHMM:

    def __init__(self, settings=HMM_CONFIG):

        self.settings = settings

        self.model = None
        self.scaler = None

        self.feature_names = None
        self.state_order = None
        self.state_mapping = None

        self.train_start = None
        self.train_end = None

        self.train_log_likelihood = None
        self.initialization_results = None
        self.state_occupancy = None

        self.is_fitted = False


    # ==============================================
    # 2. Input validation
    # ==============================================

    def validate_input(self, df, training=False):

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if df.empty:
            raise ValueError("Input is empty.")

        if not isinstance(
            df.index,
            pd.DatetimeIndex
        ):
            raise TypeError(
                "DatetimeIndex is required."
            )

        if df.index.has_duplicates:
            raise ValueError(
                "Duplicate dates detected."
            )

        if not df.index.is_monotonic_increasing:
            raise ValueError(
                "Dates must be sorted."
            )

        if df.columns.has_duplicates:
            raise ValueError(
                "Duplicate features detected."
            )

        expected_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq="ME"
        )

        if not df.index.equals(expected_index):
            raise ValueError(
                "Monthly continuity check failed."
            )

        X = df.to_numpy(dtype=np.float64)

        if not np.isfinite(X).all():
            raise ValueError(
                "NaN or infinite values detected."
            )

        if training:

            if len(df) < self.settings.min_train_months:
                raise ValueError(
                    "Insufficient training observations."
                )

            if np.any(np.std(X, axis=0) <= 0):
                raise ValueError(
                    "Constant training feature detected."
                )

        elif self.feature_names is not None:

            if list(df.columns) != self.feature_names:
                raise ValueError(
                    "Feature names or order mismatch."
                )

        return X


    # ==============================================
    # 3. Multiple initialization
    # ==============================================

    def fit_multiple_initializations(self, X):

        best_model = None
        best_score = -np.inf
        best_occupancy = None

        records = []

        for i in range(self.settings.n_init):

            seed = self.settings.random_seed + i

            try:

                model = GaussianHMM(
                    n_components=self.settings.n_states,
                    covariance_type=(
                        self.settings.covariance_type
                    ),
                    n_iter=self.settings.max_iter,
                    tol=self.settings.tol,
                    min_covar=self.settings.min_covar,
                    random_state=seed,
                    implementation="log"
                )

                model.fit(X)

                score = float(model.score(X))

                history = np.asarray(
                    list(model.monitor_.history),
                    dtype=float
                )

                if len(history) >= 2:

                    last_delta = (
                        history[-1] - history[-2]
                    )

                    converged = (
                        abs(last_delta)
                        <= self.settings.tol
                    )

                else:

                    last_delta = np.nan
                    converged = False

                # Training-only posterior probabilities
                posterior = model.predict_proba(X)

                occupancy = posterior.sum(axis=0)

                valid_occupancy = np.all(
                    occupancy
                    >= self.settings.min_state_observations
                )

                valid_parameters = (
                    np.isfinite(model.means_).all()
                    and np.isfinite(model.covars_).all()
                    and np.isfinite(model.transmat_).all()
                    and np.isfinite(model.startprob_).all()
                    and np.all(
                        model.transmat_.sum(axis=1)
                        > 0
                    )
                )

                valid_model = (
                    np.isfinite(score)
                    and converged
                    and valid_occupancy
                    and valid_parameters
                )

                records.append({
                    "seed": seed,
                    "log_likelihood": score,
                    "converged": converged,
                    "iterations": model.monitor_.iter,
                    "last_delta": last_delta,
                    "min_occupancy": float(
                        occupancy.min()
                    ),
                    "valid": valid_model
                })

                if valid_model and score > best_score:

                    best_model = model
                    best_score = score
                    best_occupancy = occupancy

            except Exception as e:

                records.append({
                    "seed": seed,
                    "valid": False,
                    "error": str(e)
                })

        self.initialization_results = pd.DataFrame(
            records
        )

        if best_model is None:

            raise RuntimeError(
                "No valid HMM initialization found.\n"
                + self.initialization_results.to_string()
            )

        self.train_log_likelihood = best_score
        self.state_occupancy = best_occupancy

        return best_model


    # ==============================================
    # 4. Economic state mapping
    # ==============================================

    def map_economic_states(self):

        if self.model is None:
            raise RuntimeError(
                "Model must be fitted first."
            )

        if len(self.feature_names) == 3:

            mapping_weights = dict(
                self.settings.baseline_mapping_weights
            )

        else:

            mapping_weights = dict(
                self.settings.extended_mapping_weights
            )

        weights = np.array([
            mapping_weights.get(name, 0.0)
            for name in self.feature_names
        ])

        if np.all(weights == 0):
            raise ValueError(
                "No economic mapping features found."
            )

        economic_scores = (
            self.model.means_ @ weights
        )

        # Descending economic score:
        # Expansion -> Neutral -> Contraction
        self.state_order = np.argsort(
            -economic_scores,
            kind="stable"
        )

        self.state_mapping = {
            int(state): regime
            for state, regime in zip(
                self.state_order,
                self.settings.regime_names
            )
        }

        self.economic_scores = economic_scores

        return self.state_mapping


    # ==============================================
    # 5. Model fitting
    # ==============================================

    def fit(self, df):

        self.is_fitted = False

        X = self.validate_input(
            df,
            training=True
        )

        self.feature_names = list(df.columns)

        self.train_start = df.index.min()
        self.train_end = df.index.max()

        # Fit scaler on training observations only
        self.scaler = StandardScaler()

        X_scaled = self.scaler.fit_transform(X)

        self.model = (
            self.fit_multiple_initializations(
                X_scaled
            )
        )

        self.map_economic_states()

        self.is_fitted = True

        return self


    # ==============================================
    # 6. Diagonal Gaussian emission log probability
    # ==============================================

    def _emission_log_probability(self, X_scaled):

        means = np.asarray(
            self.model.means_,
            dtype=float
        )

        covars = np.asarray(
            self.model.covars_,
            dtype=float
        )

        # hmmlearn may expose diagonal covariance
        # as full diagonal matrices.
        if covars.ndim == 3:

            variances = np.diagonal(
                covars,
                axis1=1,
                axis2=2
            )

        elif covars.ndim == 2:

            variances = covars

        else:

            raise ValueError(
                "Unexpected covariance shape."
            )

        if (
            not np.isfinite(variances).all()
            or np.any(variances <= 0)
        ):
            raise ValueError(
                "Invalid Gaussian variances."
            )

        diff = (
            X_scaled[:, None, :]
            - means[None, :, :]
        )

        log_prob = -0.5 * np.sum(
            np.log(
                2.0 * np.pi
                * variances[None, :, :]
            )
            + diff ** 2
            / variances[None, :, :],
            axis=2
        )

        return log_prob


    # ==============================================
    # 7. Forward filtering
    # ==============================================

    def forward_filter(
        self,
        df,
        initial_posterior=None,
        return_log_likelihood=False
    ):

        if not self.is_fitted:
            raise RuntimeError(
                "Model is not fitted."
            )

        X = self.validate_input(df)

        X_scaled = self.scaler.transform(X)

        log_emission = (
            self._emission_log_probability(
                X_scaled
            )
        )

        with np.errstate(divide="ignore"):

            log_transition = np.log(
                self.model.transmat_
            )

            log_start = np.log(
                self.model.startprob_
            )

        n_obs = len(df)
        n_states = self.settings.n_states

        filtered = np.zeros(
            (n_obs, n_states),
            dtype=float
        )

        predictive_log_likelihood = np.zeros(
            n_obs,
            dtype=float
        )

        if initial_posterior is None:

            log_prior = log_start

        else:

            # Input posterior must be in native
            # HMM state order.
            posterior = np.asarray(
                initial_posterior,
                dtype=float
            )

            if posterior.shape != (n_states,):
                raise ValueError(
                    "Invalid initial posterior shape."
                )

            if (
                not np.isfinite(posterior).all()
                or np.any(posterior < 0)
                or not np.isclose(
                    posterior.sum(), 1.0
                )
            ):
                raise ValueError(
                    "Invalid initial posterior."
                )

            with np.errstate(divide="ignore"):

                log_prior = logsumexp(
                    np.log(posterior)[:, None]
                    + log_transition,
                    axis=0
                )

        for t in range(n_obs):

            if t > 0:

                log_prior = logsumexp(
                    log_alpha[:, None]
                    + log_transition,
                    axis=0
                )

            log_joint = (
                log_prior + log_emission[t]
            )

            normalizer = logsumexp(log_joint)

            if not np.isfinite(normalizer):
                raise FloatingPointError(
                    "Invalid filtering normalizer."
                )

            log_alpha = (
                log_joint - normalizer
            )

            filtered[t] = np.exp(log_alpha)

            predictive_log_likelihood[t] = (
                normalizer
            )

        # Reorder native HMM states into
        # Expansion, Neutral, Contraction.
        ordered = filtered[:, self.state_order]

        result = pd.DataFrame(
            ordered,
            index=df.index,
            columns=self.settings.regime_names
        )

        if not np.allclose(
            result.sum(axis=1),
            1.0,
            atol=1e-10
        ):
            raise RuntimeError(
                "Probability normalization failed."
            )

        if return_log_likelihood:

            log_likelihood = pd.Series(
                predictive_log_likelihood,
                index=df.index,
                name="predictive_log_likelihood"
            )

            return result, log_likelihood

        return result


    # ==============================================
    # 8. Native state posterior conversion
    # ==============================================

    def to_native_posterior(self, probabilities):

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        native = np.zeros(
            self.settings.n_states,
            dtype=float
        )

        native[self.state_order] = probabilities

        return native


    # ==============================================
    # 9. Transition matrix
    # ==============================================

    def get_transition_matrix(self):

        if not self.is_fitted:
            raise RuntimeError(
                "Model is not fitted."
            )

        ordered_matrix = self.model.transmat_[
            np.ix_(
                self.state_order,
                self.state_order
            )
        ]

        return pd.DataFrame(
            ordered_matrix,
            index=self.settings.regime_names,
            columns=self.settings.regime_names
        )


    # ==============================================
    # 10. Expected regime duration
    # ==============================================

    def get_expected_duration(self):

        transition = (
            self.get_transition_matrix()
        )

        diagonal = np.diag(
            transition.to_numpy()
        )

        with np.errstate(divide="ignore"):

            duration = 1.0 / (1.0 - diagonal)

        return pd.Series(
            duration,
            index=self.settings.regime_names,
            name="expected_duration_months"
        )


    # ==============================================
    # 11. Economic state characteristics
    # ==============================================

    def get_state_characteristics(
        self,
        standardized=False
    ):

        if not self.is_fitted:
            raise RuntimeError(
                "Model is not fitted."
            )

        means = self.model.means_[
            self.state_order
        ]

        if not standardized:

            means = self.scaler.inverse_transform(
                means
            )

        result = pd.DataFrame(
            means,
            index=self.settings.regime_names,
            columns=self.feature_names
        )

        result["economic_score"] = (
            self.economic_scores[
                self.state_order
            ]
        )

        result["effective_observations"] = (
            self.state_occupancy[
                self.state_order
            ]
        )

        return result


    # ==============================================
    # 12. Model diagnostics
    # ==============================================

    def get_model_diagnostics(self):

        n = self.settings.n_states
        d = len(self.feature_names)

        # Initial state probabilities
        # + transition probabilities
        # + Gaussian means
        # + diagonal Gaussian variances
        n_parameters = (
            (n - 1)
            + n * (n - 1)
            + 2 * n * d
        )

        n_obs = int(
            self.scaler.n_samples_seen_
        )

        ll = self.train_log_likelihood

        return {
            "train_start": self.train_start,
            "train_end": self.train_end,
            "n_observations": n_obs,
            "n_features": d,
            "n_parameters": n_parameters,
            "log_likelihood": ll,
            "aic": 2 * n_parameters - 2 * ll,
            "bic": (
                n_parameters * np.log(n_obs)
                - 2 * ll
            ),
            "valid_initializations": int(
                self.initialization_results[
                    "valid"
                ].sum()
            )
        }


    # ==============================================
    # 13. Model persistence
    # ==============================================

    def save_model(self, model_path, scaler_path):

        if not self.is_fitted:
            raise RuntimeError(
                "Model is not fitted."
            )

        model_path = Path(model_path)
        scaler_path = Path(scaler_path)

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        scaler_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(self, model_path)

        joblib.dump(
            self.scaler,
            scaler_path
        )

        return model_path, scaler_path


# ==================================================
# 14. Walk-forward HMM
# ==================================================

def walk_forward_hmm(
    df,
    settings=HMM_CONFIG,
    start_date=None,
    verbose=True
):

    if start_date is None:

        start_date = settings.walk_forward_start

    start_date = pd.Timestamp(start_date)

    evaluation_dates = df.index[
        df.index >= start_date
    ]

    if len(evaluation_dates) == 0:
        raise ValueError(
            "No walk-forward evaluation dates."
        )

    model = None
    native_posterior = None

    probability_records = []
    refit_records = []

    for date in evaluation_dates:

        refit = (
            model is None
            or date.month in settings.retrain_months
        )

        if refit:

            # Current observation excluded from
            # parameter estimation.
            train_df = df.loc[
                df.index < date
            ]

            model = RegimeHMM(settings)

            model.fit(train_df)

            # Reconstruct posterior under the
            # newly estimated parameters.
            train_probabilities = (
                model.forward_filter(train_df)
            )

            native_posterior = (
                model.to_native_posterior(
                    train_probabilities.iloc[-1]
                )
            )

            diagnostics = (
                model.get_model_diagnostics()
            )

            diagnostics["refit_date"] = date

            refit_records.append(diagnostics)

            if verbose:

                print(
                    f"[REFIT] {date.date()} | "
                    f"Train: {len(train_df)} | "
                    f"LL: "
                    f"{model.train_log_likelihood:.2f}"
                )

        current_df = df.loc[[date]]

        probabilities, log_likelihood = (
            model.forward_filter(
                current_df,
                initial_posterior=native_posterior,
                return_log_likelihood=True
            )
        )

        current_probability = (
            probabilities.iloc[0]
        )

        native_posterior = (
            model.to_native_posterior(
                current_probability
            )
        )

        record = current_probability.to_dict()

        record["date"] = date

        record["dominant_regime"] = (
            current_probability.idxmax()
        )

        record["regime_confidence"] = float(
            current_probability.max()
        )

        record["model_train_end"] = (
            model.train_end
        )

        record["refit"] = refit

        # Density adjustment from standardized
        # coordinates to original feature units.
        jacobian = np.log(
            model.scaler.scale_
        ).sum()

        record["predictive_log_likelihood"] = (
            float(log_likelihood.iloc[0])
            - jacobian
        )

        probability_records.append(record)

    regime_df = pd.DataFrame(
        probability_records
    ).set_index("date")

    refit_df = pd.DataFrame(
        refit_records
    ).set_index("refit_date")

    probability_columns = list(
        settings.regime_names
    )

    if not np.allclose(
        regime_df[probability_columns].sum(axis=1),
        1.0,
        atol=1e-10
    ):
        raise RuntimeError(
            "Invalid walk-forward probabilities."
        )

    if not (
        regime_df["model_train_end"]
        < regime_df.index
    ).all():
        raise RuntimeError(
            "Look-ahead bias detected."
        )

    return regime_df, refit_df, model


# ==================================================
# 15. Dynamic factor weight allocation
# ==================================================

def calculate_dynamic_weights(
    regime_df,
    regime_weights,
    factor_groups,
    settings=HMM_CONFIG
):

    regime_names = list(
        settings.regime_names
    )

    P = regime_df[
        regime_names
    ].to_numpy(dtype=float)

    W = np.array([
        regime_weights[name]
        for name in regime_names
    ], dtype=float)

    expected_shape = (
        len(regime_names),
        len(factor_groups)
    )

    if W.shape != expected_shape:
        raise ValueError(
            "Invalid regime weight matrix shape."
        )

    if not np.isfinite(W).all():
        raise ValueError(
            "Non-finite factor weights."
        )

    if np.any(W < 0):
        raise ValueError(
            "Negative factor weights detected."
        )

    if not np.allclose(
        W.sum(axis=1),
        1.0
    ):
        raise ValueError(
            "Regime weights must sum to one."
        )

    if (
        not np.isfinite(P).all()
        or np.any(P < 0)
        or not np.allclose(P.sum(axis=1), 1.0)
    ):
        raise ValueError(
            "Invalid regime probabilities."
        )

    dynamic_weights = P @ W

    result = pd.DataFrame(
        dynamic_weights,
        index=regime_df.index,
        columns=factor_groups
    )

    if not np.allclose(
        result.sum(axis=1),
        1.0,
        atol=1e-10
    ):
        raise RuntimeError(
            "Dynamic weight normalization failed."
        )

    return result
