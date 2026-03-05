# env/agents.py
import numpy as np

class Agent:
    def __init__(self, x, y, speed, agent_type='pursuer'):
        self.x = x
        self.y = y
        self.speed = speed
        self.type = agent_type
        self.trajectory = [(x, y)]

    def move(self, angle, dt=1.0):
        """根据弧度angle移动"""
        self.x += self.speed * np.cos(angle) * dt
        self.y += self.speed * np.sin(angle) * dt
        self.trajectory.append((self.x, self.y))

    def move_towards(self, target, dt=1.0):
        """直接向目标点移动"""
        dx = target[0] - self.x
        dy = target[1] - self.y
        dist = np.hypot(dx, dy)
        if dist < 1e-6:
            return
        self.x += self.speed * dx / dist * dt
        self.y += self.speed * dy / dist * dt
        self.trajectory.append((self.x, self.y))

    def distance_to(self, other):
        return np.hypot(self.x - other.x, self.y - other.y)

    def get_pos(self):
        return np.array([self.x, self.y])

    def reset_trajectory(self):
        self.trajectory = [(self.x, self.y)]
