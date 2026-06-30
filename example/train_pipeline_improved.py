#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Improved Training Pipeline for EasyCarla Offline RL

This script provides an improved pipeline for training both an expert model using
behavioral cloning and then applying Q-learning offline RL to improve upon the
expert demonstrations with better stability.
"""

import os
import sys
import torch
import argparse
from datetime import datetime

# Add project root to path to fix module import issues when running from terminal
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from train_expert import train_expert_model
from train_ql_improved import train_ql_model


def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='训练管道')

    # 数据集参数
    parser.add_argument('--data_path', type=str,
                        default='./dataset_expert_only.hdf5',
                        help='离线数据集路径')

    # 模型参数
    parser.add_argument('--state_dim', type=int, default=307,
                        help='状态空间维度')
    parser.add_argument('--action_dim', type=int, default=3,
                        help='动作空间维度')
    parser.add_argument('--max_action', type=float, default=1.0,
                        help='最大动作值')

    # 专家模型训练参数
    parser.add_argument('--expert_epochs', type=int, default=200,
                        help='专家模型训练的轮数')
    parser.add_argument('--expert_iterations_per_epoch', type=int, default=500,
                        help='每个轮次的专家模型训练迭代次数')
    parser.add_argument('--expert_batch_size', type=int, default=4096,
                        help='专家模型训练的批量大小')
    parser.add_argument('--expert_lr', type=float, default=1e-4,
                        help='专家模型训练的学习率')
    parser.add_argument('--expert_n_timesteps', type=int, default=7,
                        help='专家模型训练的扩散时间步长')
    parser.add_argument('--expert_beta_schedule', type=str, default='vp',
                        help='专家模型训练的扩散模型的β计划')
    parser.add_argument('--expert_lr_decay', action='store_true', default=True,
                        help='是否为专家模型启用学习率衰减')
    parser.add_argument('--expert_lr_maxt', type=int, default=1000,
                        help='专家模型学习率衰减的最大步数')

    # Q学习模型训练参数
    parser.add_argument('--ql_epochs', type=int, default=200,
                        help='Q学习模型训练的轮数')
    parser.add_argument('--ql_iterations_per_epoch', type=int, default=500,
                        help='每个轮次的Q学习模型训练迭代次数')
    parser.add_argument('--ql_batch_size', type=int, default=4096,
                        help='Q学习模型训练的批量大小')
    parser.add_argument('--ql_lr', type=float, default=2e-5,
                        help='Q学习模型训练的学习率')
    parser.add_argument('--ql_n_timesteps', type=int, default=7,
                        help='Q学习模型训练的扩散时间步长')
    parser.add_argument('--ql_beta_schedule', type=str, default='vp',
                        help='Q学习模型训练的扩散模型的β计划')
    parser.add_argument('--eta', type=float, default=1.0,  # Fixed eta value
                        help='Q学习模型训练的权重（固定值）')
    parser.add_argument('--ql_lr_decay', action='store_true', default=True,
                        help='是否为Q学习模型启用学习率衰减')
    parser.add_argument('--ql_lr_maxt', type=int, default=2000,
                        help='Q学习模型学习率衰减的最大步数')

    # 保存参数
    parser.add_argument('--expert_save_dir', type=str, default='./params_bc_improved',
                        help='专家模型检查点保存目录')
    parser.add_argument('--ql_save_dir', type=str, default='./params_offline_dql_improved',
                        help='Q学习模型检查点保存目录')

    # 管道控制参数
    parser.add_argument('--skip_expert', action='store_true',
                        help='是否跳过专家模型训练，直接使用已存在模型')
    parser.add_argument('--expert_model_path', type=str, default=None,
                        help='Q学习模型初始化时使用的专家模型路径')

    # 优化标志
    # 注意：AMP和梯度累积参数已被移除
    parser.add_argument('--pin_memory', action='store_true', default=True,
                        help='是否为数据加载器启用固定内存，以加快GPU数据传输速度')
    parser.add_argument('--num_workers', type=int, default=6,
                        help='数据加载器的工作进程数量')

    args = parser.parse_args()

    # 打印管道信息
    print("=" * 50)
    print("训练流程")
    print("=" * 50)
    print(f"数据集路径: {args.data_path}")
    print(f"状态空间维度: {args.state_dim}, 动作空间维度: {args.action_dim}")
    print(f"专家模型扩散时间步长: {args.expert_n_timesteps}, QL模型扩散时间步长: {args.ql_n_timesteps}")
    print(f"专家模型扩散模型的β计划: {args.expert_beta_schedule}, QL模型扩散模型的β计划: {args.ql_beta_schedule}")
    print(f"专家模型批量大小: {args.expert_batch_size}, QL模型批量大小: {args.ql_batch_size}")
    print(f"专家模型学习率: {args.expert_lr}, QL模型学习率: {args.ql_lr}")
    print(f"是否为专家模型启用学习率衰减: {args.expert_lr_decay}, 是否为QL模型启用学习率衰减: {args.ql_lr_decay}")
    print(f"专家模型学习率衰减的最大步数: {args.expert_lr_maxt}, QL模型学习率衰减的最大步数: {args.ql_lr_maxt}")
    print(f"专家模型训练轮数: {args.expert_epochs}, QL模型训练轮数: {args.ql_epochs}")
    print(f"是否为数据加载器启用固定内存: {args.pin_memory}, 数据加载器的工作进程数量: {args.num_workers}")
    print(f"QL模型训练的权重 (ETA): {args.eta}")
    print("=" * 50)

    # 步骤1：使用行为克隆训练专家模型
    if not args.skip_expert:
        print("\nStep 1: 训练专家模型 (行为克隆)")
        print("-" * 50)
        
        # 如果不存在专家保存目录，则创建
        os.makedirs(args.expert_save_dir, exist_ok=True)

        # 创建专家训练的参数
        expert_args = argparse.Namespace(
            data_path=args.data_path,
            state_dim=args.state_dim,
            action_dim=args.action_dim,
            max_action=args.max_action,
            epochs=args.expert_epochs,
            iterations_per_epoch=args.expert_iterations_per_epoch,
            batch_size=args.expert_batch_size,
            lr=args.expert_lr,
            discount=0.99,
            tau=0.005,
            beta_schedule=args.expert_beta_schedule,
            n_timesteps=args.expert_n_timesteps,
            lr_decay=args.expert_lr_decay,
            lr_maxt=args.expert_lr_maxt,
            save_dir=args.expert_save_dir,
            save_freq=50,
            pin_memory=args.pin_memory,
            num_workers=args.num_workers
        )

        # 训练专家模型
        expert_model = train_expert_model(expert_args)
        expert_model_path = os.path.join(args.expert_save_dir, "actor_best.pth")
    else:
        print("\nStep 1: 跳过专家模型训练")
        print("-" * 50)
        if args.expert_model_path:
            expert_model_path = args.expert_model_path
            print(f"使用已存在的专家模型: {expert_model_path}")
        else:
            # 在保存目录中查找最佳专家模型
            expert_model_path = os.path.join(args.expert_save_dir, "actor_best.pth")
            if os.path.exists(expert_model_path):
                print(f"使用已存在的专家模型: {expert_model_path}")
            else:
                raise FileNotFoundError(f"未找到专家模型在 {expert_model_path}")

    # 步骤2：使用专家模型作为初始化训练Q学习模型
    print("\nStep 2: 训练 Q-Learning 模型 (使用专家模型初始化)")
    print("-" * 50)
    
    # 如果不存在Q学习保存目录，则创建
    os.makedirs(args.ql_save_dir, exist_ok=True)

    # 创建Q学习训练的参数
    ql_args = argparse.Namespace(
        data_path=args.data_path,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        max_action=args.max_action,
        epochs=args.ql_epochs,
        iterations_per_epoch=args.ql_iterations_per_epoch,
        batch_size=args.ql_batch_size,
        lr=args.ql_lr,
        discount=0.99,
        tau=0.005,
        eta=args.eta,
        beta_schedule=args.ql_beta_schedule,
        n_timesteps=args.ql_n_timesteps,
        ema_decay=0.995,
        step_start_ema=1000,
        update_ema_every=5,
        lr_decay=args.ql_lr_decay,
        lr_maxt=args.ql_lr_maxt,
        grad_norm=1.0,
        max_q_backup=False,
        expert_model_path=expert_model_path,
        save_dir=args.ql_save_dir,
        save_freq=20,
        pin_memory=args.pin_memory,
        num_workers=args.num_workers
    )

    # 训练Q学习模型
    ql_model = train_ql_model(ql_args)
    ql_model_path = os.path.join(args.ql_save_dir, "best.pth")
    print(f"已保存 Q-Learning 模型到 {ql_model_path}")

    print("\n" + "=" * 50)
    print("已成功完成!")
    print("=" * 50)
    print(f"专家模型: {expert_model_path}")
    print(f"Q-Learning 模型: {ql_model_path}")
    print("=" * 50)

    return expert_model_path, ql_model_path


if __name__ == "__main__":
    main()