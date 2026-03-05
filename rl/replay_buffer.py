# rl/replay_buffer.py - 经验回放池
import random
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, transition):
        """
        保存一次状态转移记录
        transition: (obs, state, actions, reward, next_obs, next_state, done)
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """随机采样一个批次的数据"""
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)
