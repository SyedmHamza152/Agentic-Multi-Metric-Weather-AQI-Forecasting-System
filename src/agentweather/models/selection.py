"""Model selection rules. Only VALIDATION scores decide; test scores are reported but never used to choose.

1. Candidates are ranked by their validation primary metric (lower is better for every primary metric here:
   RMSE, Brier score, circular MAE).
2. The best candidate must beat the naive baseline ("same hour yesterday") by `baseline_margin`.
3. It replaces an already registered model only if it beats that model, scored on the SAME new validation window,
   by `replace_margin`.
LSTM is a candidate like any other: nothing assumes it wins.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from agentweather.models.metrics import primary_metric_name


def primary_score(evaluation: Optional[Dict[str, Any]], metric: str) -> Optional[float]:
    if not evaluation:
        return None
    value = evaluation["overall"].get(primary_metric_name(metric))
    return None if value is None else float(value)


def beats(score: Optional[float], reference: Optional[float], margin: float) -> bool:
    """True if `score` is better (lower) than `reference` by at least `margin` (a fraction of the reference)."""
    if score is None or reference is None:
        return False
    if reference <= 0:
        return score < reference
    return score < reference * (1.0 - margin)


def select_best(candidates: Dict[str, Dict[str, Any]], baseline_val: Optional[Dict[str, Any]], metric: str,
                baseline_margin: float) -> Tuple[Optional[str], str]:
    """-> (winning family or None, explanation)."""
    scored = {f: primary_score(c.get("val"), metric) for f, c in candidates.items() if c.get("status") == "ok"}
    scored = {f: s for f, s in scored.items() if s is not None}
    if not scored:
        return None, "no candidate model produced a validation score"
    family = min(scored, key=scored.get)
    base = primary_score(baseline_val, metric)
    if base is None:
        return None, "baseline could not be scored on the validation window"
    if not beats(scored[family], base, baseline_margin):
        return None, (f"best model '{family}' ({primary_metric_name(metric)} {scored[family]:.4g}) does not beat "
                      f"the 24h-ago baseline ({base:.4g}) by the required margin of {baseline_margin:.0%}")
    return family, f"'{family}' has the best validation {primary_metric_name(metric)} ({scored[family]:.4g} vs baseline {base:.4g})"


def should_replace(challenger: Optional[float], champion: Optional[float], margin: float) -> Tuple[bool, str]:
    if champion is None:
        return True, "no usable registered model to compare against"
    if beats(challenger, champion, margin):
        return True, f"challenger {challenger:.4g} beats registered model {champion:.4g} by >= {margin:.0%}"
    return False, f"challenger {challenger:.4g} does not beat registered model {champion:.4g} by {margin:.0%}"
