from dataclasses import dataclass


@dataclass(frozen=True)
class HMMConfig:

    # Model specification
    n_states: int = 3
    covariance_type: str = "diag"

    # EM optimization
    max_iter: int = 500
    tol: float = 1e-4
    n_init: int = 10
    random_seed: int = 42

    # Numerical stability
    min_covar: float = 1e-4
    probability_floor: float = 1e-300

    # Minimum effective observations per state
    min_state_observations: int = 5

    # Training specification
    min_train_months: int = 120
    initial_train_end: str = "2017-12-31"
    walk_forward_start: str = "2018-01-01"

    # Quarterly expanding-window refit
    retrain_months: tuple = (1, 4, 7, 10)

    # Economic regime labels
    regime_names: tuple = (
        "Expansion",
        "Neutral",
        "Contraction"
    )

    # Baseline economic state mapping
    baseline_mapping_weights: tuple = (
        ("industrial_production", 1.0),
        ("exchange_rate", -1.0),
        ("bond_yield_10y", 0.0)
    )

    # Extended economic state mapping
    extended_mapping_weights: tuple = (
        ("industrial_production", 1.0),
        ("exchange_rate", -1.0),
        ("bond_yield_10y", 0.0),
        ("leading_index", 1.0),
        ("exports", 1.0),
        ("cpi", 0.0),
        ("term_spread", 0.0),
        ("vix", -1.0)
    )


HMM_CONFIG = HMMConfig()
