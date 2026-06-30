#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Expert Model Training Script for EasyCarla Offline RL

This script trains an expert model using behavioral cloning from the offline dataset.
The trained expert model will be used as initialization for the Q-learning algorithm.
"""

import os
import sys
import torch
import numpy as np
import argparse

# Add project root to path to fix module import issues when running from terminal
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from example.utils.dataset_loader import ReplayBuffer
from example.agents.bc_diffusion import Diffusion_BC


def train_expert_model(args):
    """
    使用行为克隆训练专家模型
    从离线数据集中学习专家策略，作为Q学习算法的初始化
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

    # 初始化专家模型（基于扩散模型的行为克隆）
    expert_model = Diffusion_BC(
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        max_action=args.max_action,
        device=device,
        discount=args.discount,
        tau=args.tau,
        beta_schedule=args.beta_schedule,
        n_timesteps=args.n_timesteps,
        lr=args.lr,
        lr_decay=getattr(args, 'lr_decay', False),
        lr_maxt=getattr(args, 'lr_maxt', 1000),
    )

    print("专家模型初始化完成")

    # 训练循环
    total_iterations = 0
    for epoch in range(args.epochs):
        # 每个epoch进行指定次数的训练迭代
        metrics = expert_model.train(
            replay_buffer=replay_buffer,
            iterations=args.iterations_per_epoch,
            batch_size=args.batch_size,
            log_writer=None,
            epoch=epoch  # 传递epoch用于学习率调度
        )

        # 计算平均指标
        avg_bc_loss = np.mean(metrics['bc_loss'])

        # 打印训练进度
        print(f"第 {epoch + 1}/{args.epochs} 个epoch, BC Loss: {avg_bc_loss:.6f}")

        # 定期保存模型检查点
        if (epoch + 1) % args.save_freq == 0:
            expert_model.save_model(args.save_dir, id=epoch + 1)
            print(f"已保存第 {epoch + 1} 个epoch的检查点")

        total_iterations += args.iterations_per_epoch

    # 保存最终模型
    best_model_path = f'{args.save_dir}/actor_best.pth'
    torch.save(expert_model.actor.state_dict(), best_model_path)
    print(f"已保存最终专家模型到 {best_model_path}")

    return expert_model


def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='训练专家模型')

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
    parser.add_argument('--lr', type=float, default=2e-4,
                        help='学习率')
    
    # 优化参数
    parser.add_argument('--compile_model', action='store_true',
                        help='使用PyTorch 2.0+编译模型')
    parser.add_argument('--pin_memory', action='store_true',
                        help='使用固定内存加载数据')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载的工作线程数')

    # 模型超参数
    parser.add_argument('--discount', type=float, default=0.99,
                        help='折扣因子')
    parser.add_argument('--tau', type=float, default=0.005,
                        help='目标网络更新率')
    parser.add_argument('--beta_schedule', type=str, default='linear',
                        help='扩散模型的Beta schedule')
    parser.add_argument('--n_timesteps', type=int, default=100,
                        help='扩散模型的时间步长')

    # 保存参数
    parser.add_argument('--save_dir', type=str, default='./params_expert',
                        help='保存模型检查点的目录')
    parser.add_argument('--save_freq', type=int, default=50,
                        help='检查点保存频率（以epoch为单位）')

    args = parser.parse_args()

    # 打印训练信息
    print("=" * 50)
    print("专家模型训练")
    print("=" * 50)
    print(f"数据集: {args.data_path}")
    print(f"状态空间维度: {args.state_dim}, 动作空间维度: {args.action_dim}")
    print(f"轮数: {args.epochs}, 每个epoch的训练迭代次数: {args.iterations_per_epoch}")
    print(f"批次大小: {args.batch_size}, 学习率: {args.lr}")
    print(f"保存检查点目录: {args.save_dir}")
    print("=" * 50)
    
    # 训练专家模型
    expert_model = train_expert_model(args)

    print("专家模型训练完成!")


if __name__ == "__main__":
    main()