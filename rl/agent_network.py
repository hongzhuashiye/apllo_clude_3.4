# rl/agent_network.py
"""
根源解决版：使用带层归一化（LayerNorm）的纯前馈网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AgentNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, config):
        """
        单智能体局部网络
        """
        super(AgentNetwork, self).__init__()

        # 第一层网络与归一化
        self.fc1 = nn.Linear(obs_dim, config.RNN_HIDDEN_DIM)
        self.ln1 = nn.LayerNorm(config.RNN_HIDDEN_DIM)

        # 第二层网络与归一化
        self.fc2 = nn.Linear(config.RNN_HIDDEN_DIM, config.RNN_HIDDEN_DIM)
        self.ln2 = nn.LayerNorm(config.RNN_HIDDEN_DIM)

        # 输出层
        self.fc3 = nn.Linear(config.RNN_HIDDEN_DIM, action_dim)

        # 正交初始化
        if config.USE_ORTHOGONAL_INIT:
            nn.init.orthogonal_(self.fc1.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(self.fc1.bias, 0)

            nn.init.orthogonal_(self.fc2.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(self.fc2.bias, 0)

            nn.init.orthogonal_(self.fc3.weight, gain=0.01)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, obs):
        """
        前向传播
        obs: (batch_size, obs_dim)
        """
        # 通过全连接层 -> 层归一化 -> 激活函数
        x = F.relu(self.ln1(self.fc1(obs)))
        x = F.relu(self.ln2(self.fc2(x)))
        q_values = self.fc3(x)

        return q_values