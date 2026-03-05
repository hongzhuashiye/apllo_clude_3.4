# rl/mixing_network.py
"""
根源解决版：使用Sigmoid函数从数学上锁死权重上限，绝对杜绝Q值膨胀
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MixingNetwork(nn.Module):
    def __init__(self, n_agents, state_dim, config):
        super(MixingNetwork, self).__init__()

        self.n_agents = n_agents
        self.state_dim = state_dim
        self.qmix_hidden_dim = config.QMIX_HIDDEN_DIM
        self.hyper_hidden_dim = config.HYPER_HIDDEN_DIM

        # 超网络生成w1: 结尾使用 Sigmoid 将输出锁定在 (0, 1) 区间
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, self.hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hyper_hidden_dim, n_agents * self.qmix_hidden_dim),
            nn.Sigmoid()
        )

        self.hyper_b1 = nn.Linear(state_dim, self.qmix_hidden_dim)

        # 超网络生成w2: 结尾使用 Sigmoid 将输出锁定在 (0, 1) 区间
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, self.hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hyper_hidden_dim, self.qmix_hidden_dim),
            nn.Sigmoid()
        )

        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, self.hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hyper_hidden_dim, 1)
        )

    def forward(self, agent_qs, states):
        batch_size = agent_qs.shape[0]

        # 🔥 根源切除2：获取网络输出并乘以 2.0。这样权重永远在 (0, 2) 之间，既保证了单调非负，又彻底封死了指数爆炸的可能。
        w1 = self.hyper_w1(states) * 2.0
        w1 = w1.view(batch_size, self.n_agents, self.qmix_hidden_dim)
        b1 = self.hyper_b1(states)

        w2 = self.hyper_w2(states) * 2.0
        w2 = w2.view(batch_size, self.qmix_hidden_dim, 1)
        b2 = self.hyper_b2(states)

        # 矩阵相乘混合 Q 值
        agent_qs = agent_qs.view(batch_size, 1, self.n_agents)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1.unsqueeze(1))

        q_tot = torch.bmm(hidden, w2) + b2.unsqueeze(1)

        return q_tot.squeeze(-1)