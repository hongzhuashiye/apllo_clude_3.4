# algorithms/apollonius.py
import numpy as np

class ApolloniusCircle:
    def __init__(self, pursuer, evader, alpha):
        self.p = pursuer
        self.e = evader
        self.alpha = alpha
        self.cx, self.cy = self.compute_center()
        self.r = self.compute_radius()

    def compute_center(self):
        """公式(7)"""
        denom = 1 - self.alpha**2
        cx = (self.e.x - self.alpha**2 * self.p.x) / denom
        cy = (self.e.y - self.alpha**2 * self.p.y) / denom
        return cx, cy

    def compute_radius(self):
        """公式(8)"""
        dist = self.p.distance_to(self.e)
        return (self.alpha / (1 - self.alpha**2)) * dist

    def contains(self, point):
        """判断点是否在圆内（包括边界）"""
        dx = point[0] - self.cx
        dy = point[1] - self.cy
        return dx*dx + dy*dy <= self.r*self.r + 1e-8

    def get_boundary_points(self, n_points=360):
        """获取圆上的离散点"""
        angles = np.linspace(0, 2*np.pi, n_points)
        x = self.cx + self.r * np.cos(angles)
        y = self.cy + self.r * np.sin(angles)
        return np.stack([x, y], axis=1)

def compute_all_circles(pursuers, evader, alpha):
    return [ApolloniusCircle(p, evader, alpha) for p in pursuers]
