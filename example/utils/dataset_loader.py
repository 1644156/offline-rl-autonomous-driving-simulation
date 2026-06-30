# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
import h5py
import random
from torch.utils.data import Dataset, DataLoader


class OfflineDataset(Dataset):
    """
    离线强化学习数据集类
    用于加载和访问存储在HDF5文件中的离线数据
    """
    def __init__(self, data_path):
        """
        初始化数据集，从HDF5文件中加载离线数据
        """
        # 从HDF5文件加载数据
        with h5py.File(data_path, 'r') as f:
            self.observations = np.array(f['observations'][:])      # 状态观测
            self.actions = np.array(f['actions'][:])              # 动作
            self.rewards = np.array(f['rewards'][:])              # 奖励
            self.next_observations = np.array(f['next_observations'][:])  # 下一状态
            self.dones = np.array(f['done'][:])                   # 终止标志
        
        self.size = len(self.observations)
        print(f"已加载数据集，包含 {self.size} 个转换")
        print(f"观察数据形状: {self.observations.shape}")
        print(f"动作数据形状: {self.actions.shape}")
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return (
            self.observations[idx],
            self.actions[idx],
            self.next_observations[idx],
            self.rewards[idx],
            self.dones[idx]
        )


class ReplayBuffer(object):
    """
    经验回放缓冲区类
    用于高效地存储和采样离线强化学习数据
    """
    def __init__(self, data_path, device, pin_memory=False, num_workers=0, batch_size=256):
        """
        使用离线数据集初始化经验回放缓冲区
        """
        self.device = device
        self.pin_memory = pin_memory
        self.num_workers = num_workers
        self.batch_size = batch_size
        
        # 创建数据集
        dataset = OfflineDataset(data_path)
        
        # 创建数据加载器
        self.data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else 2
        )
        
        # 为了随机采样，仍需要直接访问数据
        with h5py.File(data_path, 'r') as f:
            self.observations = torch.tensor(f['observations'][:], dtype=torch.float32)
            self.actions = torch.tensor(f['actions'][:], dtype=torch.float32)
            self.rewards = torch.tensor(f['rewards'][:], dtype=torch.float32)
            self.next_observations = torch.tensor(f['next_observations'][:], dtype=torch.float32)
            self.dones = torch.tensor(f['done'][:], dtype=torch.float32)

        # 如果不使用DataLoader，将数据移至设备
        if not pin_memory:
            self.observations = self.observations.to(self.device)
            self.actions = self.actions.to(self.device)
            self.rewards = self.rewards.to(self.device)
            self.next_observations = self.next_observations.to(self.device)
            self.dones = self.dones.to(self.device)

        self.size = len(self.observations)
        
        # 预分配索引以加快采样速度
        self.max_batch_size = batch_size * 10  # 为更大的批次预分配
        # 当pin_memory=True时，在CPU上使用索引以避免设备不匹配
        indices_device = 'cpu' if pin_memory else device
        self.indices_buffer = torch.randint(0, self.size, (self.max_batch_size,), device=indices_device)

    def sample(self, batch_size):
        """
        从经验回放缓冲区中采样一批转换数据
        """
        # 如果批次大小小于等于最大预分配大小，使用预分配的缓冲区
        if batch_size <= self.max_batch_size:
            indices = self.indices_buffer[:batch_size]
            # 为下次使用重新生成索引
            if batch_size == self.max_batch_size:
                indices_device = 'cpu' if self.pin_memory else self.device
                self.indices_buffer = torch.randint(0, self.size, (self.max_batch_size,), device=indices_device)
            else:
                indices_device = 'cpu' if self.pin_memory else self.device
                self.indices_buffer[:batch_size] = torch.randint(0, self.size, (batch_size,), device=indices_device)
        else:
            # 对于更大的批次，生成新的索引
            indices_device = 'cpu' if self.pin_memory else self.device
            indices = torch.randint(0, self.size, (batch_size,), device=indices_device)

        states = self.observations[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_states = self.next_observations[indices]
        dones = self.dones[indices]

        # 如果使用pin_memory，将数据移至设备
        if self.pin_memory:
            states = states.to(self.device, non_blocking=True)
            actions = actions.to(self.device, non_blocking=True)
            rewards = rewards.to(self.device, non_blocking=True)
            next_states = next_states.to(self.device, non_blocking=True)
            dones = dones.to(self.device, non_blocking=True)

        # 将dones转换为not_done以便在强化学习算法中使用
        not_dones = 1.0 - dones

        return states, actions, next_states, rewards, not_dones

    def get_all_data(self):
        """
        Return all data in the buffer
        """
        # Move to device if using pin_memory
        if self.pin_memory:
            observations = self.observations.to(self.device, non_blocking=True)
            actions = self.actions.to(self.device, non_blocking=True)
            next_observations = self.next_observations.to(self.device, non_blocking=True)
            rewards = self.rewards.to(self.device, non_blocking=True)
            dones = self.dones.to(self.device, non_blocking=True)
        else:
            observations = self.observations
            actions = self.actions
            next_observations = self.next_observations
            rewards = self.rewards
            dones = self.dones
            
        not_dones = 1.0 - dones
        return observations, actions, next_observations, rewards, not_dones