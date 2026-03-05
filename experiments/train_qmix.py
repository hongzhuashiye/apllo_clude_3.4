# experiments/train_qmix.py
import sys
import os
import numpy as np
import torch
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.pursuit_env import PursuitEvasionEnv
from rl.qmix import QMIX
from rl.replay_buffer import ReplayBuffer
from utils.config import Config
from utils.logger import Logger


def evaluate_policy(env, qmix, n_eval_episodes=10):
    eval_rewards = []
    eval_steps = []
    wins = 0

    for _ in range(n_eval_episodes):
        obs, state = env.reset()
        episode_reward = 0
        step = 0
        done = False

        while not done and step < Config.MAX_STEPS:
            actions = qmix.select_actions(obs, eval_mode=True)
            obs, state, reward, done, info = env.step(actions)

            episode_reward += reward
            step += 1

        eval_rewards.append(episode_reward)
        eval_steps.append(step)

        if info['St'] < Config.AREA_THRESHOLD or env._is_captured():
            wins += 1

    avg_reward = np.mean(eval_rewards)
    avg_steps = np.mean(eval_steps)
    win_rate = wins / n_eval_episodes

    return avg_reward, avg_steps, win_rate


def train(n_pursuers=4, resume_from=None):
    Config.print_config()
    env = PursuitEvasionEnv(n_pursuers=n_pursuers, config=Config)

    obs_dim = env.get_obs().shape[1]
    state_dim = env.get_state().shape[0]
    action_dim = 15

    qmix = QMIX(n_pursuers, state_dim, obs_dim, action_dim, Config)
    buffer = ReplayBuffer(Config.BUFFER_SIZE)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"logs/{n_pursuers}v1_{timestamp}"
    logger = Logger(log_dir)

    start_episode = 0
    if resume_from:
        qmix.load_models(resume_from)
        print(f"从 {resume_from} 恢复训练")

    total_steps = 0
    best_win_rate = 0.0
    early_stop_counter = 0

    for episode in range(start_episode, Config.N_EPISODES):
        obs, state = env.reset()
        episode_reward = 0
        episode_loss = 0
        loss_count = 0

        for step in range(Config.MAX_STEPS):
            actions = qmix.select_actions(obs, eval_mode=False)
            next_obs, next_state, reward, done, info = env.step(actions)

            buffer.push((obs, state, actions, reward, next_obs, next_state, done))

            episode_reward += reward
            obs = next_obs
            state = next_state
            total_steps += 1

            if len(buffer) > Config.BATCH_SIZE:
                batch = buffer.sample(Config.BATCH_SIZE)
                loss = qmix.learn(batch)
                episode_loss += loss
                loss_count += 1

            qmix.update_epsilon(total_steps)

            if done:
                break

        avg_loss = episode_loss / max(loss_count, 1)

        logger.log_scalar('train/episode_reward', episode_reward, episode)
        logger.log_scalar('train/episode_steps', step + 1, episode)
        logger.log_scalar('train/loss', avg_loss, episode)
        logger.log_scalar('train/epsilon', qmix.epsilon, episode)
        logger.log_scalar('train/buffer_size', len(buffer), episode)

        if (episode + 1) % Config.LOG_INTERVAL == 0:
            print(f"Episode {episode + 1}/{Config.N_EPISODES} | "
                  f"Steps: {step + 1} | "
                  f"Reward: {episode_reward:.2f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Epsilon: {qmix.epsilon:.3f} | "
                  f"Buffer: {len(buffer)}")

        if (episode + 1) % Config.EVAL_INTERVAL == 0:
            avg_reward, avg_steps, win_rate = evaluate_policy(env, qmix, n_eval_episodes=10)

            logger.log_scalar('eval/avg_reward', avg_reward, episode)
            logger.log_scalar('eval/avg_steps', avg_steps, episode)
            logger.log_scalar('eval/win_rate', win_rate, episode)

            if win_rate > best_win_rate:
                best_win_rate = win_rate
                save_path = f"models/{n_pursuers}v1_best"
                os.makedirs("models", exist_ok=True)
                qmix.save_models(save_path)

            if win_rate >= Config.EARLY_STOP_THRESHOLD:
                early_stop_counter += 1
                if early_stop_counter >= Config.EARLY_STOP_PATIENCE:
                    break
            else:
                early_stop_counter = 0

        if (episode + 1) % Config.SAVE_INTERVAL == 0:
            save_path = f"models/{n_pursuers}v1_episode_{episode + 1}"
            os.makedirs("models", exist_ok=True)
            qmix.save_models(save_path)

    save_path = f"models/{n_pursuers}v1_final"
    os.makedirs("models", exist_ok=True)
    qmix.save_models(save_path)
    logger.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='训练QMIX')
    parser.add_argument('--n_pursuers', type=int, default=4, help='追捕者数量')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复训练')
    args = parser.parse_args()
    train(n_pursuers=args.n_pursuers, resume_from=args.resume)