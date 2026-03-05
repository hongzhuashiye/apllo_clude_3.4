# algorithms/neighbor_id.py
import numpy as np

def neighbor_identifying(pursuer_idx, circles, n_points=360):
    """
    算法1：判断第i个pursuer是否是evader的邻居
    """
    n = len(circles)
    if n == 1:
        return True

    boundary = circles[pursuer_idx].get_boundary_points(n_points)
    L = boundary.copy()
    other_indices = [j for j in range(n) if j != pursuer_idx]

    for j in other_indices:
        circle_j = circles[j]
        mask = np.array([circle_j.contains(pt) for pt in L])
        if not np.any(mask):
            return False
        L = L[mask]

    return True
