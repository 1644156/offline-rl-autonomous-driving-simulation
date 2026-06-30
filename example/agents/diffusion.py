import numpy as np
import torch
import torch.nn as nn

from example.utils.helpers import (cosine_beta_schedule,
                                   linear_beta_schedule,
                                   vp_beta_schedule,
                                   extract,
                                   Losses)



class Diffusion(nn.Module):
    """
    扩散模型类 - 实现去噪扩散概率模型(DDPM)
    通过逐步去噪过程从随机噪声生成动作序列
    """
    def __init__(self, state_dim, action_dim, model, max_action,
                 beta_schedule='linear', n_timesteps=100,
                 loss_type='l2', clip_denoised=True, predict_epsilon=True):
        super(Diffusion, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.model = model

        # 根据选择的调度方式生成beta参数
        if beta_schedule == 'linear':
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(n_timesteps)

        # 计算扩散过程所需的参数
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        # 注册为缓冲区，以便在模型移动时自动移动到正确的设备
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # 计算扩散q(x_t | x_{t-1})和其他过程所需的参数
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # 计算后验q(x_{t-1} | x_t, x_0)的参数
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        # 后验方差对数计算被裁剪，因为在扩散链开始时后验方差为0
        self.register_buffer('posterior_log_variance_clipped',
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                             betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.loss_fn = Losses[loss_type]()

    # ------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        '''
        从噪声预测原始信号x_0
        如果self.predict_epsilon为True，模型输出是(缩放的)噪声；
        否则，模型直接预测x_0
        '''
        if self.predict_epsilon:
            return (
                    extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                    extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, s):
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))

        if self.clip_denoised:
            x_recon.clamp_(-self.max_action, self.max_action)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    # @torch.no_grad()
    def p_sample(self, x, t, s):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s)
        noise = torch.randn_like(x)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    # @torch.no_grad()
    def p_sample_loop(self, state, shape, verbose=False, return_diffusion=False, custom_steps=None):
        device = self.betas.device

        batch_size = shape[0]
        x = torch.randn(shape, device=device)  # 从随机噪声开始

        if return_diffusion: diffusion = [x]

        # 如果提供了自定义步骤，则使用它们；否则使用默认策略
        if custom_steps is not None:
            timesteps = custom_steps
        else:
            # 使用减少步骤的快速采样策略，同时保持合理质量
            total_steps = self.n_timesteps
            
            # 创建平衡速度和质量的时间步
            # 在推理中使用更多中间步骤以获得更平滑的动作
            if total_steps <= 5:
                # 对于非常少的时间步，使用所有步骤
                timesteps = list(reversed(range(0, total_steps)))
            else:
                # 对于推理，使用更多关键点以获得更平滑的结果
                if total_steps >= 20:
                    # 对于较大的时间步，使用10-12个关键点
                    timesteps = [total_steps-1, 
                                int(total_steps*0.9), int(total_steps*0.8), int(total_steps*0.7),
                                int(total_steps*0.6), int(total_steps*0.5), int(total_steps*0.4),
                                int(total_steps*0.3), int(total_steps*0.2), int(total_steps*0.1), 0]
                else:
                    # 对于中等时间步，使用更多点
                    timesteps = [total_steps-1, 
                                int(total_steps*0.8), int(total_steps*0.6), int(total_steps*0.4),
                                int(total_steps*0.2), 0]
                
                # 移除重复项并排序
                timesteps = sorted(list(set(timesteps)), reverse=True)

        # 执行去噪采样循环
        for i in timesteps:
            timesteps_tensor = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, timesteps_tensor, state)

            if return_diffusion: diffusion.append(x)

        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)
        else:
            return x

    # @torch.no_grad()
    def sample(self, state, *args, **kwargs):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        action = self.p_sample_loop(state, shape, *args, **kwargs)
        return action.clamp_(-self.max_action, self.max_action)

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample

    def p_losses(self, x_start, state, t, weights=1.0):
        noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        x_recon = self.model(x_noisy, t, state)

        assert noise.shape == x_recon.shape

        if self.predict_epsilon:
            loss = self.loss_fn(x_recon, noise, weights)
        else:
            loss = self.loss_fn(x_recon, x_start, weights)

        return loss

    def loss(self, x, state, weights=1.0):
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(x, state, t, weights)

    def forward(self, state, *args, **kwargs):
        return self.sample(state, *args, **kwargs)

