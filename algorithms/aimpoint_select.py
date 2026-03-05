# algorithms/aimpoint_select.py
import numpy as np
from algorithms.neighbor_id import neighbor_identifying
from algorithms.apollonius import compute_all_circles

def farthest_point_on_circle(circle, evader_pos):
    """计算圆上离evader最远的点"""
    cx, cy = circle.cx, circle.cy
    r = circle.r
    xe, ye = evader_pos
    
    dx = cx - xe
    dy = cy - ye
    direction = np.array([dx, dy])
    
    if np.linalg.norm(direction) < 1e-6:
        return np.array([cx, cy])
    
    direction = direction / np.linalg.norm(direction)
    away = -direction
    point = np.array([cx, cy]) + r * away
    return point

def circle_intersections(c1, r1, c2, r2):
    """计算两个圆的交点"""
    x1, y1 = c1
    x2, y2 = c2
    D = np.hypot(x2 - x1, y2 - y1)

    if D > r1 + r2 + 1e-8 or D < abs(r1 - r2) - 1e-8 or D < 1e-10:
        return []

    a = (r1*r1 - r2*r2 + D*D) / (2*D)
    h_sq = r1*r1 - a*a
    if h_sq < 0:
        h_sq = 0
    h = np.sqrt(h_sq)

    xm = x1 + a * (x2 - x1) / D
    ym = y1 + a * (y2 - y1) / D

    dx = h * (y2 - y1) / D
    dy = h * (x2 - x1) / D

    if h < 1e-10:
        return [(xm, ym)]
    else:
        p1 = (xm + dx, ym - dy)
        p2 = (xm - dx, ym + dy)
        return [p1, p2]

def aimpoint_selection(pursuers, evader, alpha, circles=None):
    """算法2：为evader选择目标点"""
    if circles is None:
        circles = compute_all_circles(pursuers, evader, alpha)

    Nep = [i for i in range(len(pursuers)) if neighbor_identifying(i, circles)]
    if not Nep:
        return evader.get_pos()

    candidates = []

    for i in Nep:
        far = farthest_point_on_circle(circles[i], evader.get_pos())
        if all(circles[j].contains(far) for j in range(len(circles))):
            dist = np.hypot(far[0]-evader.x, far[1]-evader.y)
            candidates.append((far, dist))

    for idx, i in enumerate(Nep):
        for j in Nep[idx+1:]:
            c1 = (circles[i].cx, circles[i].cy)
            r1 = circles[i].r
            c2 = (circles[j].cx, circles[j].cy)
            r2 = circles[j].r
            inters = circle_intersections(c1, r1, c2, r2)
            for pt in inters:
                if all(circles[k].contains(pt) for k in range(len(circles))):
                    dist = np.hypot(pt[0]-evader.x, pt[1]-evader.y)
                    candidates.append((np.array(pt), dist))

    if not candidates:
        return evader.get_pos()

    best = max(candidates, key=lambda x: x[1])
    return best[0]
