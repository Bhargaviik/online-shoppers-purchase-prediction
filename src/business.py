"""Profit of acting on sessions. All money values are placeholder ASSUMPTIONS from config.yaml.

Profit per contacted session = P(purchase) x uplift_rate x value_per_conversion - cost_per_intervention.
On labelled data, the realised version replaces P(purchase) by the outcome (1 buyer, 0 non-buyer):
profit = buyers_contacted x uplift_rate x value - contacted x cost.
"""
import numpy as np
import pandas as pd


def break_even(cost: float, value: float, uplift: float) -> float:
    """Probability above which contacting a session has positive expected profit."""
    return cost / (uplift * value)


def threshold_grid(step: float) -> np.ndarray:
    return np.round(np.arange(0.0, 1.0 + step / 2, step), 6)


def profit_curve(y, p, thresholds, cost: float, value: float, uplift: float) -> pd.DataFrame:
    """For each threshold t (contact if p >= t): contacted, buyers contacted, realised profit
    (from outcomes) and the model's expected profit (from its probabilities)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    p_sorted, y_sorted = p[order], y[order]
    cum_buyers = np.concatenate([[0], np.cumsum(y_sorted)])
    cum_p = np.concatenate([[0.0], np.cumsum(p_sorted)])
    # number of sessions with p >= t
    n_contacted = np.searchsorted(-p_sorted, -np.asarray(thresholds), side="right")
    buyers = cum_buyers[n_contacted]
    return pd.DataFrame({
        "threshold": thresholds,
        "contacted": n_contacted,
        "contacted_share": n_contacted / len(y),
        "buyers_contacted": buyers,
        "profit": buyers * uplift * value - n_contacted * cost,
        "expected_profit_model": cum_p[n_contacted] * uplift * value - n_contacted * cost,
    })


def choose_threshold(y, p, thresholds, cost: float, value: float, uplift: float) -> float:
    """Threshold with the highest realised profit; on ties the highest threshold (fewer contacts)."""
    curve = profit_curve(y, p, thresholds, cost, value, uplift)
    best = curve["profit"].max()
    return float(curve.loc[curve["profit"] == best, "threshold"].max())


def decide_with_margin(y, p, thresholds, cost: float, value: float, uplift: float,
                       min_profit: float, min_contacts: int) -> dict:
    """Deployment decision rule (Stage 7): pick the profit-maximising threshold on held-out data, but
    contact NOBODY unless that best profit is at least `min_profit` AND it contacts at least `min_contacts`
    sessions. Both margins must be set in advance (and confirmed by an A/B test), never tuned on results.
    Guards against thresholds that fit a handful of lucky sessions when there is little profit to find."""
    curve = profit_curve(y, p, thresholds, cost, value, uplift)
    t = choose_threshold(y, p, thresholds, cost, value, uplift)
    row = curve.loc[curve["threshold"] == t].iloc[0]
    act = bool(row["profit"] >= min_profit and row["contacted"] >= min_contacts)
    reason = ("margin met" if act else
              f"contact nobody: best held-out profit EUR {row['profit']:,.2f} from {int(row['contacted'])} sessions "
              f"is below the margin (EUR {min_profit:,.2f}, {min_contacts} sessions)")
    return {"contact": act, "threshold": t if act else None, "best_profit": float(row["profit"]),
            "contacted": int(row["contacted"]), "reason": reason}


def profit_at_threshold(y, p, t: float, cost: float, value: float, uplift: float) -> float:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    contacted = p >= t
    return float(y[contacted].sum() * uplift * value - contacted.sum() * cost)


def profit_top_share(y, scores, share: float, cost: float, value: float, uplift: float) -> float:
    """Profit when only the top `share` of sessions by score are contacted (budget view)."""
    y = np.asarray(y)
    k = int(np.ceil(share * len(y)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y[top].sum() * uplift * value - k * cost)


def baselines(y, share: float, cost: float, value: float, uplift: float) -> dict:
    """Simple alternatives: contact nobody, everybody, or a random `share` (expected value)."""
    y = np.asarray(y)
    everybody = float(y.sum() * uplift * value - len(y) * cost)
    return {"nobody": 0.0, "everybody": everybody, "random_same_share": share * everybody}
