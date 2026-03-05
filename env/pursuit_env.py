# env/pursuit_env.py
import numpy as np
from env.agents import Agent
from algorithms.apollonius import compute_all_circles
from algorithms.neighbor_id import neighbor_identifying
from algorithms.aimpoint_select import aimpoint_selection
from algorithms.area_calc import dominant_region_area


class PursuitEvasionEnv:
    def __init__(self, n_pursuers=4, config=None):
        self.n_pursuers = n_pursuers
        self.config = config
        self.step_count = 0
        self.pursuers = []
        self.evader = None
        self.Nep = []
        self.last_positions = []
        self.circles = []
        self.initial_area = 0

        self.reward_stats = {
            'min': float('inf'),
            'max': float('-inf'),
            'sum': 0,
            'count': 0
        }

        self.vp = config.VP
        self.ve = config.VE
        self.alpha = config.ALPHA
        self.capture_radius = config.CAPTURE_RADIUS
        self.map_size = config.MAP_SIZE
        self.min_init_dist = config.MIN_INIT_DIST
        self.max_init_dist = config.MAX_INIT_DIST

        self.reset()

    def reset(self):
        self.evader = Agent(
            np.random.uniform(-5, 5),
            np.random.uniform(-5, 5),
            self.ve,
            agent_type='evader'
        )
        self.evader.vx = 0.0
        self.evader.vy = 0.0

        self.pursuers = []
        angles = np.linspace(0, 2 * np.pi, self.n_pursuers, endpoint=False)
        for i in range(self.n_pursuers):
            radius = np.random.uniform(self.min_init_dist, self.max_init_dist)
            x = self.evader.x + radius * np.cos(angles[i])
            y = self.evader.y + radius * np.sin(angles[i])
            pursuer = Agent(x, y, self.vp, agent_type='pursuer')
            pursuer.vx = 0.0
            pursuer.vy = 0.0
            self.pursuers.append(pursuer)

        self.step_count = 0
        self.last_positions = [p.get_pos() for p in self.pursuers]
        self._update_dominant_region()

        self.initial_area = dominant_region_area(
            self.pursuers, self.evader, self.alpha, self.circles
        )
        return self.get_obs(), self.get_state()

    def _update_dominant_region(self):
        self.circles = compute_all_circles(self.pursuers, self.evader, self.alpha)
        self.Nep = [i for i in range(self.n_pursuers) if neighbor_identifying(i, self.circles)]

    def step(self, actions):
        prev_pos = [p.get_pos() for p in self.pursuers]

        aim = aimpoint_selection(self.pursuers, self.evader, self.alpha, self.circles)
        dx_e = aim[0] - self.evader.x
        dy_e = aim[1] - self.evader.y
        dist_e = np.hypot(dx_e, dy_e)

        if dist_e > 1e-6:
            self.evader.vx = self.ve * (dx_e / dist_e)
            self.evader.vy = self.ve * (dy_e / dist_e)
            move_dist = self.ve * self.config.DT
            if dist_e > move_dist:
                self.evader.x += self.evader.vx * self.config.DT
                self.evader.y += self.evader.vy * self.config.DT
            else:
                self.evader.x = aim[0]
                self.evader.y = aim[1]
        self.evader.trajectory.append((self.evader.x, self.evader.y))

        self._update_dominant_region()

        for i, pursuer in enumerate(self.pursuers):
            if i in self.Nep:
                angle = self.action_to_angle(actions[i], pursuer, self.evader)
                pursuer.vx = self.vp * np.cos(angle)
                pursuer.vy = self.vp * np.sin(angle)
                pursuer.x += pursuer.vx * self.config.DT
                pursuer.y += pursuer.vy * self.config.DT
            else:
                pursuer.vx = 0.0
                pursuer.vy = 0.0
            pursuer.trajectory.append((pursuer.x, pursuer.y))

        St = dominant_region_area(self.pursuers, self.evader, self.alpha, self.circles)

        reward = self.compute_reward_exact(prev_pos, St)
        done = self.check_done(St)

        self.step_count += 1

        return self.get_obs(), self.get_state(), reward, done, {
            'St': St,
            'Nep': self.Nep.copy(),
            'raw_area': St
        }

    def compute_reward_exact(self, prev_positions, St):
        utilities = []

        for i, pursuer in enumerate(self.pursuers):
            delta_i = 1 if i in self.Nep else 0
            movement = np.linalg.norm(pursuer.get_pos() - prev_positions[i])

            # 严格按照文献公式 (17) 计算当前智能体的独立效用
            ui = -((1 - delta_i) * movement + St)
            utilities.append(ui)

        # 算法4第10行：全局奖励等于所有pursuer中效用最大值
        global_reward = max(utilities)

        # 缩放奖励避免梯度爆炸
        scaled_reward = global_reward * self.config.REWARD_SCALE

        # 截断极其恶劣的惩罚值，防止网络在初期试错时彻底崩溃
        scaled_reward = np.clip(scaled_reward, -20.0, 0.0)

        self.reward_stats['min'] = min(self.reward_stats['min'], scaled_reward)
        self.reward_stats['max'] = max(self.reward_stats['max'], scaled_reward)
        self.reward_stats['sum'] += scaled_reward
        self.reward_stats['count'] += 1

        return scaled_reward

    def action_to_angle(self, action, pursuer, evader):
        dx = evader.x - pursuer.x
        dy = evader.y - pursuer.y
        angle_to_evader = np.arctan2(dy, dx)

        if -np.pi / 4 <= angle_to_evader < np.pi / 4:
            k = 0
        elif np.pi / 4 <= angle_to_evader < 3 * np.pi / 4:
            k = 1
        elif -3 * np.pi / 4 <= angle_to_evader < -np.pi / 4:
            k = 3
        else:
            k = 2

        theta_deg = 90 * k + 6 * action
        return np.deg2rad(theta_deg)

    def check_done(self, St):
        if self._is_captured():
            return True
        if St < self.config.AREA_THRESHOLD:
            return True
        if self.step_count >= self.config.MAX_STEPS:
            return True
        return False

    def _is_captured(self):
        for pursuer in self.pursuers:
            if pursuer.distance_to(self.evader) < self.capture_radius:
                return True
        return False

    def get_obs(self):
        # 此处即为归一化的核心修正，将所有输入网络的观测值压缩至较小范围
        obs = []
        for pursuer in self.pursuers:
            obs_i = np.array([
                pursuer.x / self.map_size,
                pursuer.y / self.map_size,
                self.evader.x / self.map_size,
                self.evader.y / self.map_size,
                pursuer.vx / self.vp,
                pursuer.vy / self.vp,
                self.evader.vx / self.ve,
                self.evader.vy / self.ve
            ])
            obs.append(obs_i)
        return np.array(obs)

    def get_state(self):
        # 同样对全局状态进行归一化修正
        state = []
        for p in self.pursuers:
            state.extend([p.x / self.map_size, p.y / self.map_size])
        state.extend([self.evader.x / self.map_size, self.evader.y / self.map_size])
        return np.array(state)