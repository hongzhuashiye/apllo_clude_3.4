# rl/qmix.py
"""
根源解决版：纯净的QMIX逻辑，结合Huber Loss和奖励缩放
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from .agent_network import AgentNetwork
from .mixing_network import MixingNetwork


class QMIX:
    def __init__(self, n_agents, state_dim, obs_dim, action_dim, config):
        self.n_agents = n_agents
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"使用设备: {self.device}")

        # 使用无RNN的稳健MLP网络
        self.eval_Q_net = AgentNetwork(obs_dim, action_dim, config).to(self.device)
        self.target_Q_net = AgentNetwork(obs_dim, action_dim, config).to(self.device)
        self.target_Q_net.load_state_dict(self.eval_Q_net.state_dict())

        self.mixing_net = MixingNetwork(n_agents, state_dim, config).to(self.device)
        self.target_mixing_net = MixingNetwork(n_agents, state_dim, config).to(self.device)
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())

        params = list(self.eval_Q_net.parameters()) + list(self.mixing_net.parameters())
        self.optimizer = optim.Adam(params, lr=config.LR)

        self.epsilon = config.EPSILON_START
        self.learn_step = 0

    def select_actions(self, obs, eval_mode=False):
        actions = []
        with torch.no_grad():
            for i in range(self.n_agents):
                obs_i = torch.FloatTensor(obs[i]).unsqueeze(0).to(self.device)
                q_values = self.eval_Q_net(obs_i).squeeze(0)

                if eval_mode or np.random.rand() > self.epsilon:
                    action = q_values.argmax().item()
                else:
                    action = np.random.randint(self.action_dim)

                actions.append(action)

        return actions

    def learn(self, batch):
        obs_t = torch.FloatTensor(np.array([t[0] for t in batch])).to(self.device)
        state_t = torch.FloatTensor(np.array([t[1] for t in batch])).to(self.device)
        actions_t = torch.LongTensor(np.array([t[2] for t in batch])).to(self.device)
        rewards_t = torch.FloatTensor(np.array([t[3] for t in batch])).unsqueeze(1).to(self.device)
        next_obs_t = torch.FloatTensor(np.array([t[4] for t in batch])).to(self.device)
        next_state_t = torch.FloatTensor(np.array([t[5] for t in batch])).to(self.device)
        done_t = torch.FloatTensor(np.array([t[6] for t in batch])).unsqueeze(1).to(self.device)

        # 奖励缩放
        rewards_t = rewards_t * self.config.REWARD_SCALE

        agent_qs = []
        for i in range(self.n_agents):
            q_i = self.eval_Q_net(obs_t[:, i, :])
            q_i = q_i.gather(1, actions_t[:, i].unsqueeze(1)).squeeze(1)
            agent_qs.append(q_i)
        agent_qs = torch.stack(agent_qs, dim=1)

        q_tot = self.mixing_net(agent_qs, state_t)

        with torch.no_grad():
            next_agent_qs = []
            if self.config.USE_DOUBLE_Q:
                for i in range(self.n_agents):
                    next_q_eval = self.eval_Q_net(next_obs_t[:, i, :])
                    next_action = next_q_eval.argmax(dim=1, keepdim=True)

                    next_q_target = self.target_Q_net(next_obs_t[:, i, :])
                    next_q_i = next_q_target.gather(1, next_action).squeeze(1)
                    next_agent_qs.append(next_q_i)
            else:
                for i in range(self.n_agents):
                    next_q_i = self.target_Q_net(next_obs_t[:, i, :])
                    next_q_i = next_q_i.max(dim=1)[0]
                    next_agent_qs.append(next_q_i)

            next_agent_qs = torch.stack(next_agent_qs, dim=1)
            next_q_tot = self.target_mixing_net(next_agent_qs, next_state_t)

            y_tot = rewards_t + self.config.GAMMA * (1 - done_t) * next_q_tot

        loss = F.smooth_l1_loss(q_tot, y_tot)

        self.optimizer.zero_grad()
        loss.backward()

        if self.config.USE_GRAD_CLIP:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.GRAD_CLIP)

        self.optimizer.step()

        self.learn_step += 1
        if self.config.USE_HARD_UPDATE:
            if self.learn_step % self.config.TARGET_UPDATE_INTERVAL == 0:
                self.target_Q_net.load_state_dict(self.eval_Q_net.state_dict())
                self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())
        else:
            for target_param, param in zip(self.target_Q_net.parameters(), self.eval_Q_net.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.config.TAU) + param.data * self.config.TAU)

            for target_param, param in zip(self.target_mixing_net.parameters(), self.mixing_net.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.config.TAU) + param.data * self.config.TAU)

        return loss.item()

    def update_epsilon(self, step):
        self.epsilon = self.config.get_epsilon(step)

    def parameters(self):
        params = list(self.eval_Q_net.parameters()) + list(self.mixing_net.parameters())
        return params

    def save_models(self, path_prefix):
        torch.save({
            'eval_Q_net': self.eval_Q_net.state_dict(),
            'target_Q_net': self.target_Q_net.state_dict(),
            'mixing_net': self.mixing_net.state_dict(),
            'target_mixing_net': self.target_mixing_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'learn_step': self.learn_step
        }, f"{path_prefix}_qmix.pth")
        print(f"模型已保存到 {path_prefix}_qmix.pth")

    def load_models(self, path_prefix):
        checkpoint = torch.load(f"{path_prefix}_qmix.pth", map_location=self.device)
        self.eval_Q_net.load_state_dict(checkpoint['eval_Q_net'])
        self.target_Q_net.load_state_dict(checkpoint['target_Q_net'])
        self.mixing_net.load_state_dict(checkpoint['mixing_net'])
        self.target_mixing_net.load_state_dict(checkpoint['target_mixing_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.learn_step = checkpoint['learn_step']
        print(f"模型已从 {path_prefix}_qmix.pth 加载")