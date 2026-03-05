# experiments/visualize.py - 完整的可视化工具
"""
可视化训练后的策略表现
支持：
1. 单episode可视化
2. 多episode对比
3. 训练曲线绘制
4. 生成视频/GIF
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import torch

from env.pursuit_env import PursuitEvasionEnv
from rl.qmix import QMIX
from utils.config import Config


# 颜色定义
PURSUER_COLORS = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta']
EVADER_COLOR = 'red'
CIRCLE_ALPHA = 0.3


def plot_episode(env, qmix, save_path=None, show=True):
    """
    可视化单个episode的完整过程
    """
    obs, state = env.reset()
    done = False
    step = 0
    
    # 记录轨迹
    pursuer_trajectories = [[] for _ in range(env.n_pursuers)]
    evader_trajectory = []
    areas = []
    
    # 重置RNN
    qmix.eval_Q_net.reset_hidden()
    
    # 运行episode
    while not done and step < Config.MAX_STEPS:
        # 记录当前位置
        for i, p in enumerate(env.pursuers):
            pursuer_trajectories[i].append((p.x, p.y))
        evader_trajectory.append((env.evader.x, env.evader.y))
        areas.append(env.circles)
        
        # 选择动作
        actions = qmix.select_actions(obs, eval_mode=True)
        obs, state, reward, done, info = env.step(actions)
        step += 1
    
    # 记录最后一步
    for i, p in enumerate(env.pursuers):
        pursuer_trajectories[i].append((p.x, p.y))
    evader_trajectory.append((env.evader.x, env.evader.y))
    
    # 绘制轨迹
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 选择3个关键帧：初始、中间、结束
    frames = [0, len(evader_trajectory)//2, len(evader_trajectory)-1]
    
    for idx, frame_idx in enumerate(frames):
        ax = axes[idx]
        ax.set_aspect('equal')
        ax.set_xlim(-Config.MAP_SIZE/2, Config.MAP_SIZE/2)
        ax.set_ylim(-Config.MAP_SIZE/2, Config.MAP_SIZE/2)
        
        # 绘制阿波罗尼斯圆
        if frame_idx < len(areas):
            for i, circle in enumerate(areas[frame_idx]):
                color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
                c = Circle((circle.cx, circle.cy), circle.r, 
                          fill=False, edgecolor=color, linestyle='--', 
                          linewidth=1.5, alpha=CIRCLE_ALPHA)
                ax.add_patch(c)
        
        # 绘制轨迹
        for i, traj in enumerate(pursuer_trajectories):
            if frame_idx < len(traj):
                color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
                traj_array = np.array(traj[:frame_idx+1])
                ax.plot(traj_array[:,0], traj_array[:,1], 
                       color=color, alpha=0.5, linewidth=1)
                ax.plot(traj[frame_idx][0], traj[frame_idx][1], 
                       'o', color=color, markersize=10, label=f'P{i+1}')
        
        # 绘制evader轨迹
        if frame_idx < len(evader_trajectory):
            evader_array = np.array(evader_trajectory[:frame_idx+1])
            ax.plot(evader_array[:,0], evader_array[:,1], 
                   color=EVADER_COLOR, alpha=0.5, linewidth=1.5)
            ax.plot(evader_trajectory[frame_idx][0], evader_trajectory[frame_idx][1],
                   'o', color=EVADER_COLOR, markersize=12, label='Evader')
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(f'Step {frame_idx}')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图像已保存到 {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_animation(env, qmix, save_path=None):
    """
    创建动画
    """
    obs, state = env.reset()
    done = False
    step = 0
    
    # 记录所有帧
    frames = []
    qmix.eval_Q_net.reset_hidden()
    
    while not done and step < Config.MAX_STEPS:
        frame_data = {
            'pursuers': [(p.x, p.y) for p in env.pursuers],
            'evader': (env.evader.x, env.evader.y),
            'circles': env.circles,
            'step': step
        }
        frames.append(frame_data)
        
        actions = qmix.select_actions(obs, eval_mode=True)
        obs, state, reward, done, info = env.step(actions)
        step += 1
    
    # 创建动画
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(frame_idx):
        ax.clear()
        ax.set_aspect('equal')
        ax.set_xlim(-Config.MAP_SIZE/2, Config.MAP_SIZE/2)
        ax.set_ylim(-Config.MAP_SIZE/2, Config.MAP_SIZE/2)
        
        frame = frames[frame_idx]
        
        # 绘制圆
        for i, circle in enumerate(frame['circles']):
            color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
            c = Circle((circle.cx, circle.cy), circle.r,
                      fill=False, edgecolor=color, linestyle='--',
                      linewidth=1.5, alpha=CIRCLE_ALPHA)
            ax.add_patch(c)
        
        # 绘制pursuers
        for i, (x, y) in enumerate(frame['pursuers']):
            color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
            ax.plot(x, y, 'o', color=color, markersize=12)
        
        # 绘制evader
        ax.plot(frame['evader'][0], frame['evader'][1], 
               'o', color=EVADER_COLOR, markersize=14)
        
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Step {frame["step"]}')
    
    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                  interval=200, repeat=True)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        anim.save(save_path, writer='pillow', fps=5)
        print(f"动画已保存到 {save_path}")
    
    plt.show()


def plot_training_curves(log_dir):
    """
    绘制训练曲线
    从TensorBoard日志中读取数据
    """
    from tensorboard.backend.event_processing import event_accumulator
    
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()
    
    # 获取标量数据
    tags = ea.Tags()['scalars']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 绘制奖励曲线
    if 'train/episode_reward' in tags:
        rewards = [(s.step, s.value) for s in ea.Scalars('train/episode_reward')]
        steps, values = zip(*rewards)
        axes[0, 0].plot(steps, values, alpha=0.6)
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
    
    # 绘制胜率曲线
    if 'eval/win_rate' in tags:
        win_rates = [(s.step, s.value) for s in ea.Scalars('eval/win_rate')]
        steps, values = zip(*win_rates)
        axes[0, 1].plot(steps, values, 'g-', linewidth=2)
        axes[0, 1].set_title('Win Rate')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Win Rate')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 绘制步数曲线
    if 'eval/avg_steps' in tags:
        steps_data = [(s.step, s.value) for s in ea.Scalars('eval/avg_steps')]
        steps, values = zip(*steps_data)
        axes[1, 0].plot(steps, values, 'b-', linewidth=2)
        axes[1, 0].set_title('Average Steps')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 绘制损失曲线
    if 'train/loss' in tags:
        losses = [(s.step, s.value) for s in ea.Scalars('train/loss')]
        steps, values = zip(*losses)
        axes[1, 1].plot(steps, values, 'r-', alpha=0.6)
        axes[1, 1].set_title('Training Loss')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{log_dir}/training_curves.png', dpi=150)
    print(f"训练曲线已保存到 {log_dir}/training_curves.png")
    plt.show()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='可视化QMIX策略')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径前缀')
    parser.add_argument('--n_pursuers', type=int, default=4, help='追捕者数量')
    parser.add_argument('--mode', type=str, default='episode', 
                       choices=['episode', 'animation', 'curves'],
                       help='可视化模式')
    parser.add_argument('--log_dir', type=str, default=None, help='日志目录（用于绘制曲线）')
    
    args = parser.parse_args()
    
    if args.mode == 'curves':
        if not args.log_dir:
            print("错误：绘制曲线需要指定 --log_dir")
            sys.exit(1)
        plot_training_curves(args.log_dir)
    else:
        # 创建环境和智能体
        env = PursuitEvasionEnv(n_pursuers=args.n_pursuers, config=Config)
        obs_dim = env.get_obs().shape[1]
        state_dim = env.get_state().shape[0]
        action_dim = 15
        
        qmix = QMIX(args.n_pursuers, state_dim, obs_dim, action_dim, Config)
        qmix.load_models(args.model_path)
        
        if args.mode == 'episode':
            save_path = f'results/{args.n_pursuers}v1_visualization.png'
            plot_episode(env, qmix, save_path=save_path, show=True)
        elif args.mode == 'animation':
            save_path = f'results/{args.n_pursuers}v1_animation.gif'
            create_animation(env, qmix, save_path=save_path)
