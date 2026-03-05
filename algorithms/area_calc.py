# algorithms/area_calc.py
import numpy as np
from algorithms.apollonius import compute_all_circles

try:
    from shapely.geometry import Point
    from shapely.ops import unary_union
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False

def dominant_region_area(pursuers, evader, alpha, circles=None, grid_res=0.05):
    """计算主导区域面积"""
    if circles is None:
        circles = compute_all_circles(pursuers, evader, alpha)

    if not circles:
        return 0.0

    if SHAPELY_AVAILABLE:
        try:
            circles_poly = []
            for c in circles:
                center = Point(c.cx, c.cy)
                circle = center.buffer(c.r, resolution=64)
                circles_poly.append(circle)
            
            if not circles_poly:
                return 0.0
            
            intersection = circles_poly[0]
            for poly in circles_poly[1:]:
                intersection = intersection.intersection(poly)
                if intersection.is_empty:
                    return 0.0
            
            area = intersection.area
            max_area = min(np.pi * c.r**2 for c in circles) * 1.1
            return min(area, max_area)
            
        except Exception as e:
            pass
    
    # 网格采样方法
    min_r = min(c.r for c in circles)
    all_x = [c.cx for c in circles] + [evader.x]
    all_y = [c.cy for c in circles] + [evader.y]
    
    margin = min_r * 1.5
    center_x = np.mean(all_x)
    center_y = np.mean(all_y)
    
    min_x = center_x - margin
    max_x = center_x + margin
    min_y = center_y - margin
    max_y = center_y + margin

    x = np.arange(min_x, max_x, grid_res)
    y = np.arange(min_y, max_y, grid_res)
    
    if len(x) == 0 or len(y) == 0:
        return 0.0
        
    X, Y = np.meshgrid(x, y)
    points = np.stack([X.ravel(), Y.ravel()], axis=1)

    inside = np.ones(len(points), dtype=bool)
    for circle in circles:
        dx = points[:,0] - circle.cx
        dy = points[:,1] - circle.cy
        inside &= (dx*dx + dy*dy <= circle.r*circle.r)

    area = np.sum(inside) * grid_res * grid_res
    max_area = min(np.pi * c.r**2 for c in circles) * 1.1
    return min(area, max_area)
