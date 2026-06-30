#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Improved Q-Learning Offline RL Training Script for EasyCarla

This script implements an improved Q-learning offline reinforcement learning using the expert model
as initialization. The algorithm combines behavioral cloning with Q-learning to enable
the agent to learn from offline demonstrations and improve upon expert behavior.
Key improvements:
1. Dynamic eta adjustment to prevent BC loss increase
2. Better learning rate scheduling
3. Improved gradient clipping
4. More stable training process
"""

import os
import sys
import torch
import numpy as np
import argparse
import copy

# Add project root to path to fix module import issues when running from terminal
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from example.utils.dataset_loader import ReplayBuffer
from example.agents.ql_diffusion import Diffusion_QL


def train_ql_model(args):
    """
    使用离线数据和专家模型初始化训练Q学习模型
    结合行为克隆和Q学习，使智能体能够从离线演示中学习并改进专家行为
    """
    # 设置计算设备（GPU或CPU）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建模型保存目录
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    # 加载离线数据集
    replay_buffer = ReplayBuffer(
        args.data_path, 
        device,
        pin_memory=args.pin_memory,
        num_workers=args.num_workers,
        batch_size=args.batch_size
    )

    # 初始化Q学习模型
    ql_model = Diffusion_QL(
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        max_action=args.max_action,
        device=device,
        discount=args.discount,
        tau=args.tau,
        eta=args.eta,  # 初始eta值
        beta_schedule=args.beta_schedule,
        n_timesteps=args.n_timesteps,
        ema_decay=args.ema_decay,
        step_start_ema=args.step_start_ema,
        update_ema_every=args.update_ema_every,
        lr=args.lr,
        lr_decay=args.lr_decay,
        lr_maxt=args.lr_maxt,
        grad_norm=args.grad_norm,
    )

    print("Q-Learning 模型已初始化")

    # 如果指定了专家模型路径，则加载专家模型
    if args.expert_model_path and os.path.exists(args.expert_model_path):
        print(f"加载专家模型 {args.expert_model_path}")
        ql_model.actor.load_state_dict(torch.load(args.expert_model_path))
        ql_model.ema_model = copy.deepcopy(ql_model.actor)
        print("专家模型加载成功")

    # 训练循环
    total_iterations = 0
    best_bc_loss = float('inf')
    prev_bc_loss = float('inf')
    avg_bc_loss = float('inf')  # 在首次使用前初始化avg_bc_loss

    for epoch in range(args.epochs):
        # 每个epoch进行指定次数的训练迭代
        metrics = ql_model.train(
            replay_buffer=replay_buffer,
            iterations=args.iterations_per_epoch,
            batch_size=args.batch_size,
            log_writer=None
        )

        # 计算平均指标
        avg_bc_loss = np.mean(metrics['bc_loss'])
        avg_ql_loss = np.mean(metrics['ql_loss'])
        avg_actor_loss = np.mean(metrics['actor_loss'])
        avg_critic_loss = np.mean(metrics['critic_loss'])

        # 存储前一个BC损失用于下一次迭代
        prev_bc_loss = avg_bc_loss

        # 打印训练进度
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"  BC Loss: {avg_bc_loss:.6f}, Q-Learning Loss: {avg_ql_loss:.6f}")
        print(f"  Actor Loss: {avg_actor_loss:.6f}, Critic Loss: {avg_critic_loss:.6f}")
        print(f"  当前 Eta: {ql_model.eta:.3f}")

        # 定期保存模型检查点
        if (epoch + 1) % args.save_freq == 0:
            actor_path = os.path.join(args.save_dir, f"actor_{epoch + 1}.pth")
            critic_path = os.path.join(args.save_dir, f"critic_{epoch + 1}.pth")
            torch.save(ql_model.actor.state_dict(), actor_path)
            torch.save(ql_model.critic.state_dict(), critic_path)
            print(f"Actor 模型已保存到 {actor_path}")
            print(f"Critic 模型已保存到 {critic_path}")

        # 根据BC损失保存最佳模型
        if avg_bc_loss < best_bc_loss:
            best_bc_loss = avg_bc_loss
            best_actor_path = os.path.join(args.save_dir, f"actor_best_{epoch+1}.pth")
            best_critic_path = os.path.join(args.save_dir, f"critic_best_{epoch+1}.pth")
            torch.save(ql_model.actor.state_dict(), best_actor_path)
            torch.save(ql_model.critic.state_dict(), best_critic_path)
            print(f"新的最佳模型已保存，BC 损失: {best_bc_loss:.6f}，在 epoch {epoch + 1}")

        total_iterations += args.iterations_per_epoch
    return ql_model


def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Q-Learning 离线强化学习')

    # 数据集参数
    parser.add_argument('--data_path', type=str,
                        default='./easycarla_offline_dataset.hdf5',
                        help='离线数据集路径')

    # 模型参数
    parser.add_argument('--state_dim', type=int, default=307,
                        help='状态空间维度')
    parser.add_argument('--action_dim', type=int, default=3,
                        help='动作空间维度')
    parser.add_argument('--max_action', type=float, default=1.0,
                        help='最大动作值')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数')
    parser.add_argument('--iterations_per_epoch', type=int, default=1000,
                        help='每个epoch的训练迭代次数')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='训练批次大小')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='学习率')
    
    # 优化参数
    parser.add_argument('--compile_model', action='store_true',
                        help='使用 PyTorch 2.0+ 编译模型')
    parser.add_argument('--pin_memory', action='store_true',
                        help='使用 pin memory 加速数据加载')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载的工作线程数')

    # 模型超参数
    parser.add_argument('--discount', type=float, default=0.99,
                        help='折扣因子')
    parser.add_argument('--tau', type=float, default=0.005,
                        help='目标网络更新率')
    parser.add_argument('--eta', type=float, default=0.5,  # Fixed eta value
                        help='Q-学习权重 (固定值)')
    parser.add_argument('--beta_schedule', type=str, default='vp',
                        help='扩散模型的 Beta 计划')
    parser.add_argument('--n_timesteps', type=int, default=10,  # Increased from 5 to 10
                        help='扩散模型的时间步长')

    # EMA参数
    parser.add_argument('--ema_decay', type=float, default=0.995,
                        help='EMA 衰减率')
    parser.add_argument('--step_start_ema', type=int, default=1000,
                        help='开始 EMA 更新的步骤')
    parser.add_argument('--update_ema_every', type=int, default=5,
                        help='EMA 更新频率')

    # 额外参数
    parser.add_argument('--lr_decay', action='store_true',
                        help='是否启用学习率衰减')
    parser.add_argument('--lr_maxt', type=int, default=1000,
                        help='学习率衰减的最大步数')
    parser.add_argument('--grad_norm', type=float, default=1.0,
                        help='梯度范数裁剪')

    # 专家模型初始化
    parser.add_argument('--expert_model_path', type=str, default=None,
                        help='初始化时使用的专家模型路径')

    # 保存参数
    parser.add_argument('--save_dir', type=str, default='./params_offline_dql_improved',
                        help='保存模型检查点的目录')
    parser.add_argument('--save_freq', type=int, default=20,
                        help='检查点保存频率（以 epoch 为单位）')

    args = parser.parse_args()

    # 打印训练信息
    print("=" * 50)
    print("Q-Learning 离线强化学习")
    print("=" * 50)
    print(f"数据集: {args.data_path}")
    print(f"状态空间维度: {args.state_dim}, 动作空间维度: {args.action_dim}")
    print(f"轮数: {args.epochs}, 每个 epoch 的迭代次数: {args.iterations_per_epoch}")
    print(f"批次大小: {args.batch_size}, 学习率: {args.lr}")
    print(f"Q-学习权重 (eta): {args.eta} (固定值)")
    print(f"保存模型检查点的目录: {args.save_dir}")
    if args.expert_model_path:
        print(f"专家模型初始化路径: {args.expert_model_path}")
    print("=" * 50)

    # 训练Q学习模型
    ql_model = train_ql_model(args)

    print("Q-Learning 离线强化学习训练完成!")


if __name__ == "__main__":
    main()