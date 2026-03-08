from __future__ import annotations

from typing import Dict, List, Optional


def get_pair_correlation(correlations: Optional[Dict], a: str, b: str) -> Optional[float]:
    """Return correlation value for a pair (a,b) checking both directions.

    correlations is expected to be a nested dict like correlations[a][b] -> float.
    Returns None if not available.
    """
    if not correlations:
        return None
    val = correlations.get(a, {}).get(b)
    if val is None:
        val = correlations.get(b, {}).get(a)
    return val


def build_correlation_evidence(anchor: str, candidates: List[str], correlations: Optional[Dict]) -> str:
    """Build a human-readable evidence block from correlation values.

    - anchor: the main node (e.g., current parent)
    - candidates: list of candidate nodes to check against
    - correlations: optional nested dict with correlation values
    Returns an evidence string or empty string if no values found.
    """
    if not correlations or not candidates:
        return ""

    lines: List[str] = []
    for cand in candidates:
        corr_val = get_pair_correlation(correlations, anchor, cand)
        if corr_val is not None:
            lines.append(f'- Correlation between "{anchor}" and "{cand}": {corr_val:.4f}')

    if not lines:
        return ""

    prefix = (
        "Use the following statistical correlation data as additional evidence to determine causality. "
        "High absolute correlation suggests a potential relationship, but does not prove causation. "
        "Low correlation suggests a lack of a direct strong relationship.\n"
    )
    return prefix + "\n".join(lines) + "\n"
