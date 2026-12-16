"""Deterministic score maximization with an explicit information tie-break."""
import numpy as np


def entropy_tiebreak(scores, information, tolerance=1e-10):
    """Maximize score; among numerical ties maximize information, then row order.

    This is lexicographic selection, not an extra weighted entropy term.
    The tolerance preserves the historical score-tie convention. At lambda=1
    it can sacrifice at most `tolerance` expected exits, never a larger gap.
    """
    scores = np.asarray(scores, dtype=float)
    information = np.asarray(information, dtype=float)
    if (scores.ndim != 1 or scores.size == 0 or information.shape != scores.shape
            or not np.isfinite(scores).all() or not np.isfinite(information).all()
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('Expected nonempty finite score/information vectors and nonnegative tolerance')
    tied = np.flatnonzero(scores >= scores.max() - tolerance)
    best_information = information[tied].max()
    return int(tied[np.flatnonzero(information[tied] >= best_information - tolerance)[0]])
