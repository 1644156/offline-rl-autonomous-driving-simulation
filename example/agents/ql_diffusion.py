import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from example.agents.diffusion import Diffusion
from example.agents.model import MLP, Critic
from example.utils.helpers import EMA


class Diffusion_QL(object):
    """
    扩散Q学习智能体类
    结合扩散模型和Q学习进行离线强化学习训练
    使用扩散模型生成动作，Q网络评估动作价值
    """
    def __init__(self,
                 state_dim,
                 action_dim,
                 max_action,
                 device,
                 discount,
                 tau,
                 max_q_backup=False,
                 eta=1.0,
                 beta_schedule='linear',
                 n_timesteps=50,  # 减少时间步数从100到50
                 ema_decay=0.995,
                 step_start_ema=1000,
                 update_ema_every=5,
                 lr=3e-4,
                 lr_decay=False,
                 lr_maxt=1000,
                 grad_norm=1.0,
                 ):

        # 使用MLP模型作为扩散模型的基础网络
        self.model = MLP(state_dim=state_dim, action_dim=action_dim, device=device)

        # 创建扩散模型用于动作生成
        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim, model=self.model, max_action=max_action,
                               beta_schedule=beta_schedule, n_timesteps=n_timesteps).to(device)
        
        # Actor优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.lr_decay = lr_decay
        self.grad_norm = grad_norm

        self.step = 0
        self.step_start_ema = step_start_ema
        # 指数移动平均，用于稳定训练
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.actor)
        self.update_ema_every = update_ema_every

        # 使用Critic网络评估状态-动作对的价值
        self.critic = Critic(state_dim, action_dim, use_attention=True).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4, weight_decay=1e-4)

        # 学习率调度器
        if lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=lr_maxt, eta_min=0.)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=0.)

        self.state_dim = state_dim
        self.max_action = max_action
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        self.eta = eta  # q_learning weight
        self.device = device
        self.max_q_backup = max_q_backup

    def step_ema(self):
        """更新指数移动平均模型参数"""
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.actor)

    def train(self, replay_buffer, iterations, batch_size=100, log_writer=None):
        """
        训练扩散Q学习智能体
        包括Critic网络更新和Actor网络更新
        """
        metric = {'bc_loss': [], 'ql_loss': [], 'actor_loss': [], 'critic_loss': []}
        
        for _ in range(iterations):
            # 从经验回放缓冲区采样批次数据
            state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

            """ Q Training """
            # 计算当前状态-动作对的Q值
            current_q1, current_q2 = self.critic(state, action)

            with torch.no_grad():
                if self.max_q_backup:
                    # 使用最大Q值备份策略
                    # 减少重复次数从2到1，提高训练速度
                    next_state_rpt = torch.repeat_interleave(next_state, repeats=1, dim=0)
                    next_action_rpt = self.ema_model(next_state_rpt)
                    target_q1, target_q2 = self.critic_target(next_state_rpt, next_action_rpt)
                    target_q1 = target_q1.view(batch_size, 1).max(dim=1, keepdim=True)[0]
                    target_q2 = target_q2.view(batch_size, 1).max(dim=1, keepdim=True)[0]
                    target_q = torch.min(target_q1, target_q2)
                else:
                    # 标准Q学习目标计算
                    next_action = self.ema_model(next_state)
                    target_q1, target_q2 = self.critic_target(next_state, next_action)
                    target_q = torch.min(target_q1, target_q2)

                # 确保维度正确
                if reward.dim() == 1:
                    reward = reward.unsqueeze(-1)
                if not_done.dim() == 1:
                    not_done = not_done.unsqueeze(-1)
                if target_q.dim() == 1:
                    target_q = target_q.unsqueeze(-1)

                # 计算目标Q值: r + γ * Q(s', a')
                target_q = (reward + not_done * self.discount * target_q).detach()

            # 确保当前Q值维度正确
            if current_q1.dim() == 1:
                current_q1 = current_q1.unsqueeze(-1)
            if current_q2.dim() == 1:
                current_q2 = current_q2.unsqueeze(-1)

            # 计算Critic损失
            critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
            
            # Critic更新
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.grad_norm > 0:
                critic_grad_norms = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_norm, norm_type=2)
            self.critic_optimizer.step()

            """ Policy Training """
            # 行为克隆损失 - 使扩散模型学习专家行为
            bc_loss = self.actor.loss(action, state)
            # 生成新动作
            new_action = self.actor(state)

            # 计算新动作的Q值
            q1_new_action, q2_new_action = self.critic(state, new_action)
            if np.random.uniform() > 0.5:
                q_loss = - q1_new_action.mean() / q2_new_action.abs().mean().detach()
            else:
                q_loss = - q2_new_action.mean() / q1_new_action.abs().mean().detach()
            # 总的Actor损失 = 行为克隆损失 + Q学习损失
            actor_loss = bc_loss + self.eta * q_loss
            
            # Actor更新
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.grad_norm > 0:
                actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.grad_norm, norm_type=2)
            self.actor_optimizer.step()

            # 软更新Critic目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            # 更新指数移动平均
            self.step_ema()
            self.step += 1

            metric['bc_loss'].append(bc_loss.item())
            metric['ql_loss'].append(q_loss.item())
            metric['actor_loss'].append(actor_loss.item())
            metric['critic_loss'].append(critic_loss.item())

        # 更新学习率调度器
        if self.lr_decay:
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()

        return metric

    def sample_action(self, state):
        """
        采样动作
        使用训练好的扩散模型根据当前状态生成动作
        """
        state = torch.as_tensor(state, device=self.device)
        with torch.no_grad():
            action = self.actor.sample(state)
        return action.cpu().numpy()

    def save(self, model_dir, epoch):
        """
        保存模型参数
        分别保存Actor和Critic网络的参数
        """
        torch.save(self.actor.state_dict(), f"{model_dir}/actor_{epoch}.pth")
        torch.save(self.critic.state_dict(), f"{model_dir}/critic_{epoch}.pth")

    def load(self, model_dir, epoch):
        """
        加载模型参数
        分别加载Actor和Critic网络的参数，并更新目标网络
        """
        self.actor.load_state_dict(torch.load(f"{model_dir}/actor_{epoch}.pth", map_location=self.device))
        self.critic.load_state_dict(torch.load(f"{model_dir}/critic_{epoch}.pth", map_location=self.device))
        self.critic_target = copy.deepcopy(self.critic)