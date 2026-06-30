import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from example.agents.diffusion import Diffusion
from example.agents.model import MLP


class Diffusion_BC(object):
    """
    行为克隆扩散模型类 - 使用扩散模型进行行为克隆学习
    通过模仿专家数据训练策略网络，作为Q学习的初始化
    """
    def __init__(self,
                 state_dim,
                 action_dim,
                 max_action,
                 device,
                 discount,
                 tau,
                 beta_schedule='linear',
                 n_timesteps=50,  # 减少时间步数从100到50
                 lr=2e-4,
                 lr_decay=False,
                 lr_maxt=1000,
                 ):

        # 使用MLP模型作为扩散模型的基础网络
        self.model = MLP(state_dim=state_dim, action_dim=action_dim, device=device)
        # 创建扩散模型，用于从噪声中逐步生成动作
        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim, model=self.model, max_action=max_action,
                               beta_schedule=beta_schedule, n_timesteps=n_timesteps,
                               ).to(device)
        
        # 优化器设置
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        
        # 学习率调度器设置
        self.lr_decay = lr_decay
        if self.lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(
                self.actor_optimizer, T_max=lr_maxt, eta_min=0.
            )

        self.max_action = max_action
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        self.device = device

    def train(self, replay_buffer, iterations, batch_size=100, log_writer=None, epoch=None):

        metric = {'bc_loss': [], 'ql_loss': [], 'actor_loss': [], 'critic_loss': []}
        
        for _ in range(iterations):
            # 从经验回放缓冲区中采样一批数据
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

            # 计算行为克隆损失 - 模型学习模仿专家动作
            loss = self.actor.loss(action, state)
            
            # 反向传播更新模型参数
            self.actor_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()

            # 记录训练指标
            metric['actor_loss'].append(0.)
            metric['bc_loss'].append(loss.item())
            metric['ql_loss'].append(0.)
            metric['critic_loss'].append(0.)

        # 如果启用学习率调度器且这是epoch结束时
        if self.lr_decay and epoch is not None:
            self.actor_lr_scheduler.step()

        return metric

    def sample_action(self, state):
        state = torch.as_tensor(state, device=self.device)
        with torch.no_grad():
            action = self.actor.sample(state)
        return action.cpu().numpy()

    def save_model(self, dir, id=None):
        if id is not None:
            torch.save(self.actor.state_dict(), f'{dir}/{id}.pth')
        else:
            torch.save(self.actor.state_dict(), f'{dir}/actor.pth')

    def load_model(self, dir, id=None):
        if id is not None:
            self.actor.load_state_dict(torch.load(f'{dir}/{id}.pth'))
        else:
            self.actor.load_state_dict(torch.load(f'{dir}/actor.pth'))