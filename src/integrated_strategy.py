"""Independent selection and allocation paths for the frozen 3 x 3 research grid."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .corporate_action_settlement_v2 import SettlementUnavailable
from .hrp_optimization import calculate_hrp_weights, project_hrp_weights, validate_hrp_weights
from .hysteresis_selection import select_hysteresis_portfolio
from .loyalty_selection import select_loyalty_portfolio
from .portfolio_optimization import apply_rank_calibration, optimize_portfolio
from .risk_estimation import estimate_ledoit_wolf

SELECTIONS = ("Top20", "Hysteresis", "Loyalty")
ALLOCATIONS = ("EW", "MVO", "HRP")
NAMES = (
    "AI_TOP20_EW", "AI_TOP20_MVO", "AI_TOP20_HRP_CONSTRAINED",
    "AI_HYSTERESIS_20_30_EW", "AI_HYSTERESIS_20_30_MVO", "AI_HYSTERESIS_20_30_HRP",
    "AI_LOYALTY_003_EW", "AI_LOYALTY_003_MVO", "AI_LOYALTY_003_HRP",
)


@dataclass(frozen=True)
class Strategy:
    code: str
    name: str
    selection: str
    allocation: str
    existing: bool


def build_strategy_registry():
    return tuple(Strategy(f"S{i+1:02}", name, SELECTIONS[i//3], ALLOCATIONS[i%3],
                          i in (0, 1, 2, 3, 6)) for i, name in enumerate(NAMES))


def get_strategy_actual_holdings(engine):
    return {ticker: units for ticker, units in engine.positions.items() if units > 0.}


def apply_selection_policy(ranks, holdings, members, policy):
    rows = ranks.set_index("ticker").reindex(sorted(set(ranks.ticker) | set(holdings))).reset_index()
    rows["is_member"] = rows.ticker.isin(members)
    if policy == "Loyalty":
        choice = select_loyalty_portfolio(rows, holdings, loyalty_bonus=.03)
    else:
        choice = select_hysteresis_portfolio(rows, {} if policy == "Top20" else holdings,
                                             exit_rank=20 if policy == "Top20" else 30)
    basket = rows.set_index("ticker").loc[list(choice.selected_stocks)].reset_index()
    audit = choice.selection_audit
    audit["target_selected"] = audit.ticker.isin(choice.selected_stocks)
    audit["actual_signal_units"] = audit.ticker.map(holdings).fillna(0.)
    audit["allocation_candidate_order"] = audit.ticker.map({t:i for i,t in enumerate(choice.selected_stocks,1)})
    if policy == "Hysteresis":
        audit["fallback_selected"] = audit.ticker.isin(choice.fallback_entries)
    return basket, audit


def estimate_strategy_risk(returns, signal, tickers, cfg):
    if len(tickers) != cfg["top_k"]:
        raise ValueError("Constrained allocation requires the complete 20-name basket; no replacement authorized")
    window = returns.loc[:signal, tickers].tail(cfg["risk_lookback"])
    if len(window) != cfg["risk_lookback"] or window.index[-1] != signal:
        raise ValueError("Recorded risk window unavailable through signal date")
    risk = estimate_ledoit_wolf(window, cfg["minimum_risk_observations"],
                                cfg["prediction_horizon"], cfg["annual_trading_days"])
    return risk, window


def apply_allocation_policy(basket, risk, cfg, calibration, method):
    cap, sector_cap = cfg["maximum_stock_weight"], cfg["maximum_sector_weight"]
    sectors = basket.sector.tolist()
    diagnostics = dict(projection_required=False, projection_status="NOT_APPLICABLE",
                       fallback_status="NOT_USED", fallback_reason=None)
    if method == "EW":
        weights = np.repeat(1./cfg["top_k"],len(basket))
        return weights, diagnostics
    if method == "MVO":
        mu = apply_rank_calibration(basket.alpha_score, calibration)
        weights, result = optimize_portfolio(mu,risk["lw_cov_horizon"],sectors,
                                             risk_aversion=cfg["risk_aversion"],
                                             maximum_stock_weight=cap,maximum_sector_weight=sector_cap)
        diagnostics.update(objective=result["objective"], optimizer_iterations=result["iterations"],
                           expected_returns=mu)
    elif method == "HRP":
        labels = basket.ticker.tolist()
        matrix = pd.DataFrame(risk["lw_cov_daily"],index=labels,columns=labels)
        standard = calculate_hrp_weights(matrix).weights.to_numpy()
        projected = project_hrp_weights(standard,sectors,cap,sector_cap)
        if projected.weights is None:
            raise ValueError(f"HRP {projected.status}: {projected.message}")
        weights = projected.weights
        delta = weights-standard
        diagnostics.update(projection_required=projected.status=="PROJECTED",projection_status=projected.status,
                           projection_l1_distance=float(np.abs(delta).sum()),projection_l2_distance=float(np.linalg.norm(delta)),
                           objective=projected.objective,max_constraint_violation=projected.maximum_violation,
                           standard_hrp_weights=standard)
    else:
        raise ValueError(f"Unknown allocation {method}")
    if not validate_hrp_weights(weights,sectors,cap,sector_cap):
        raise ValueError("Constrained allocation failed validation")
    diagnostics["maximum_stock_weight"]=float(weights.max())
    diagnostics["maximum_sector_weight"]=float(pd.Series(weights).groupby(sectors).sum().max())
    return weights,diagnostics


def check_unresolved(engine, blockers, date, observations):
    for key,ticker,reason in blockers.get(date,()):
        units=float(engine.positions.get(ticker,0.))
        observations[key]=units
        if units>0:
            raise SettlementUnavailable(f"{key}: {ticker} held; {reason}")


def daily_risk(weights,covariance):
    variance=float(weights @ covariance @ weights)
    volatility=np.sqrt(variance)
    component=weights*(covariance @ weights)/volatility
    return volatility,component


def build_strategy_comparison_matrix(stats, metric):
    return stats.pivot(index="selection",columns="allocation",values=metric).reindex(index=SELECTIONS,columns=ALLOCATIONS)


def calculate_observed_effect_differences(matrix):
    base=matrix.loc["Top20","EW"]
    for selection in SELECTIONS:
        for allocation in ALLOCATIONS:
            s=matrix.loc[selection,"EW"]-base
            a=matrix.loc["Top20",allocation]-base
            combined=matrix.loc[selection,allocation]-base
            yield dict(selection=selection,allocation=allocation,selection_effect=s,allocation_effect=a,
                       combined_effect=combined,interaction_difference=combined-s-a,
                       selection_within_allocation=matrix.loc[selection,allocation]-matrix.loc["Top20",allocation],
                       allocation_within_selection=matrix.loc[selection,allocation]-matrix.loc[selection,"EW"])


def build_pareto_comparison(stats):
    result=stats.copy()
    result["dominated_by"]= [
        "|".join(result.loc[result.total_return.ge(row.total_return)&result.annualized_volatility.le(row.annualized_volatility)&
                            (result.total_return.gt(row.total_return)|result.annualized_volatility.lt(row.annualized_volatility)),
                            "strategy_id"])
        for row in result.itertuples()
    ]
    result["pareto_efficient"]=result.dominated_by.eq("")
    return result
