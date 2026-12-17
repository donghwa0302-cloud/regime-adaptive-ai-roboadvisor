"""Score-based selection with fixed equal-weight allocations."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class LoyaltySelection:
    selected_stocks: tuple[str, ...]
    retained_stocks: tuple[str, ...]
    new_entries: tuple[str, ...]
    exit_candidates: tuple[str, ...]
    loyalty_rankings: pd.DataFrame
    selection_audit: pd.DataFrame

    @property
    def fallback_entries(self) -> tuple[str, ...]:
        """Compatibility with the shared monthly execution audit."""
        return ()


def select_loyalty_portfolio(
    current_rankings: pd.DataFrame,
    current_holdings: Mapping[str, float],
    target_count: int = 20,
    loyalty_bonus: float = 0.03,
) -> LoyaltySelection:
    """Use settled positive quantities and one signal's contiguous original ranks."""
    if target_count <= 0 or not isfinite(loyalty_bonus) or loyalty_bonus < 0:
        raise ValueError("Expected a positive target count and finite nonnegative bonus")
    if (current_rankings.ticker.duplicated().any()
            or not current_rankings.ticker.str.fullmatch(r"[A-Z0-9]{6}").all()):
        raise ValueError("Expected unique six-character ticker codes")
    if any(not isfinite(qty) or qty < 0 for qty in current_holdings.values()):
        raise ValueError("Invalid settled share quantity")

    audit = current_rankings.set_index("ticker").reindex(
        sorted(set(current_rankings.ticker) | set(current_holdings))
    )
    audit["previous_actual_units"] = audit.index.map(current_holdings).fillna(0.)
    audit["held_indicator"] = audit.previous_actual_units.gt(0)
    audit["loyalty_bonus"] = loyalty_bonus
    eligible = audit.is_member.eq(True) & audit.ai_rank.notna()
    ranked = audit.loc[eligible].sort_values("ai_rank")
    n = len(ranked)
    if ranked.ai_rank.tolist() != list(range(1, n + 1)):
        raise ValueError("Eligible original ranks must be unique and contiguous from one")

    audit["base_score"] = pd.Series(float("nan"), index=audit.index)
    audit["applied_bonus"] = 0.
    audit["loyalty_score"] = pd.Series(float("nan"), index=audit.index)
    audit["adjusted_rank"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    if n:
        audit.loc[eligible, "base_score"] = 1. if n == 1 else (n - ranked.ai_rank) / (n - 1)
        audit.loc[eligible & audit.held_indicator, "applied_bonus"] = loyalty_bonus
        audit.loc[eligible, "loyalty_score"] = audit.base_score + audit.applied_bonus
        # Compare the exact rational scores so ties cannot flip on FP rounding.
        bonus = Fraction(str(loyalty_bonus))
        scale = max(n - 1, 1)
        order = sorted(ranked.itertuples(),
                       key=lambda row: (-(n - int(row.ai_rank)) * bonus.denominator
                                        - scale * bonus.numerator * row.held_indicator,
                                        row.ai_rank, row.Index))
        codes = [row.Index for row in order]
        audit.loc[codes, "adjusted_rank"] = list(range(1, n + 1))
    else:
        codes = []

    selected = tuple(codes[:target_count])
    held = set(audit.index[audit.held_indicator])
    retained = tuple(ticker for ticker in selected if ticker in held)
    entries = tuple(ticker for ticker in selected if ticker not in held)
    exits = tuple(sorted(held.difference(selected)))
    audit["selected"] = audit.index.isin(selected)
    audit["zero_bonus_selected"] = audit.index.isin(ranked.index[:target_count])
    audit["bonus_induced_selection"] = audit.selected & ~audit.zero_bonus_selected
    audit["original_ai_rank"] = audit.ai_rank
    audit["original_prediction"] = audit.predicted_return_20d
    audit["rank_change"] = audit.original_ai_rank - audit.adjusted_rank
    audit["target_weight"] = audit.selected.astype(float) / target_count
    audit["decision"] = "NOT_SELECTED"
    audit.loc[list(retained), "decision"] = "RETAIN"
    audit.loc[list(entries), "decision"] = "ENTRY"
    audit.loc[list(exits), "decision"] = "EXIT"
    audit["selection_reason"] = "below adjusted selection cutoff"
    audit.loc[~eligible, "selection_reason"] = "inference unavailable"
    audit.loc[audit.is_member.eq(False), "selection_reason"] = "outside signal-day universe"
    audit.loc[audit.selected, "selection_reason"] = "within adjusted selection cutoff"
    audit.loc[audit.bonus_induced_selection, "selection_reason"] = "entered selection because of holding bonus"
    audit["reason"] = audit.selection_reason
    return LoyaltySelection(selected, retained, entries, exits,
                            audit.loc[codes].reset_index(), audit.reset_index())
