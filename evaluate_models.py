# evaluate_models.py
import os
import re
import csv
import torch
import numpy as np

from DDPG import DDPGAgent  # 依赖你的 DDPG.py
from env_simplified import SimplifiedMultiUAVEnvironment  # 依赖你的环境

def convert_soft_to_hard_allocation(allocation_soft, num_uavs, num_users):
    """
    将软分配 [N, M] 转为硬分配 [N, M]（每个用户只选一个无人机）
    与 train_ddpg.py 中的逻辑一致
    """
    allocation_hard = torch.zeros_like(allocation_soft)
    for user_id in range(num_users):
        user_probs = allocation_soft[:, user_id]
        best_uav = torch.argmax(user_probs)
        allocation_hard[best_uav, user_id] = 1.0
    return allocation_hard

def evaluate_one_episode(env, agent, max_safe_steps=2000):
    """
    与环境交互 1 个回合，返回与 train_ddpg 同名的指标：
    reward, avg_delay_sum, max_delay_sum, task_energy, move_energy
    """
    state = env.reset()

    episode_reward = 0.0
    episode_steps = 0
    episode_avg_delay = 0.0
    episode_max_delay = 0.0
    episode_task_energy = 0.0
    episode_move_energy = 0.0

    # 评估时不加噪声
    agent.actor.eval()
    agent.critic.eval()

    for _ in range(max_safe_steps):
        # 评估时：生成“软分配”，再转“硬分配”执⾏（与训练一致）
        allocation_soft, offloading, motion = agent.select_action(
            state, add_noise=False, hard=False
        )
        allocation = convert_soft_to_hard_allocation(
            allocation_soft, env.num_uavs, env.num_users
        )

        # 组装 env 动作：方向=弧度；距离=归一化距离*max_distance（与训练一致）
        actions = {}
        for uav_id in range(env.num_uavs):
            actions[f'uav_{uav_id}'] = {
                'user_competition_probs': allocation[uav_id].cpu().numpy(),
                'offloading_ratios': offloading[uav_id].cpu().numpy(),
                'movement_direction': motion[uav_id, 1].item() * np.pi,
                'movement_distance': motion[uav_id, 0].item() * agent.max_distance,
            }

        next_state, reward, done, info = env.step(actions)

        comps = info['reward_components']
        episode_reward += float(reward)
        episode_steps += 1
        # 与 train_ddpg 中的累计方式保持一致
        episode_avg_delay += float(comps['avg_delay'])
        episode_max_delay += float(comps['max_delay'])
        episode_task_energy += float(comps['total_task_energy'])
        episode_move_energy += float(comps['total_move_energy'])

        state = next_state
        if done:
            break

    # 与 train_ddpg 写 CSV 的方式对齐：avg_delay_sum 是每步平均
    avg_delay_sum = episode_avg_delay / max(1, episode_steps)

    return {
        'reward': round(episode_reward, 4),
        'avg_delay_sum': round(avg_delay_sum, 6),
        'max_delay_sum': round(episode_max_delay, 6),
        'task_energy': round(episode_task_energy, 2),
        'move_energy': round(episode_move_energy, 2),
    }

def main(
    models_dir=r"/home/niuma008/zsz/1111/saved_models/run_20251112_085322",
    output_csv="eval_results.csv",
    trajectory_file="user_trajectories_test_random.json",
    max_distance=30,
):
    # 1) 创建环境（用你的默认配置即可，num_uavs/num_users 由环境决定）
    env = SimplifiedMultiUAVEnvironment(
        num_uavs=2,
        num_users=6,
        trajectory_file=trajectory_file,
    )

    # 2) 创建 agent（结构需与训练一致）
    agent = DDPGAgent(
        n_uavs=env.num_uavs,
        n_users=env.num_users,
        lr_actor=1e-4,
        lr_critic=1e-3,
        gamma=0.99,
        tau=0.005,
        max_distance=max_distance,
    )

    # 3) 找到目录下所有 episode_*_model.pth
    if not os.path.isdir(models_dir):
        raise FileNotFoundError(f"找不到模型目录：{models_dir}")

    model_files = [
        f for f in os.listdir(models_dir)
        if f.endswith("_model.pth") and f.startswith("episode_")
    ]
    if not model_files:
        raise FileNotFoundError(f"目录中未找到模型文件：{models_dir}")

    # 按 episode 数排序
    def parse_ep(s):
        m = re.search(r"episode_(\d+)_model\.pth", s)
        return int(m.group(1)) if m else 0

    model_files.sort(key=parse_ep)

    # 4) 逐个模型评估并写入 CSV
    fieldnames = ['model', 'reward', 'avg_delay_sum', 'max_delay_sum', 'task_energy', 'move_energy']
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for mf in model_files:
            path = os.path.join(models_dir, mf)
            # 加载模型参数
            agent.load(path)
            # 单回合评估
            metrics = evaluate_one_episode(env, agent)
            row = {'model': mf, **metrics}
            writer.writerow(row)
            print(f"✓ {mf} -> {metrics}")

    print(f"\n全部评估完成，结果已保存到：{output_csv}")

if __name__ == "__main__":
    # 默认评估你的指定目录；需要改目录或输出名可直接改 main 的入参
    main()
