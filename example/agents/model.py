import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from example.utils.helpers import SinusoidalPosEmb


class ModalityAttention(nn.Module):
    """
    模态注意力模块 - 保留核心功能，减少计算复杂度
    专注于不同输入模态(激光雷达、自车状态、车辆、路径点、车道)的注意力权重分配
    """
    def __init__(self, state_dim, hidden_dim=128):
        super(ModalityAttention, self).__init__()
        # 特征模态划分：激光雷达(240)、自车状态(9)、附近车辆(20)、路径点(30)、车道(8)
        self.modalities = {
            'lidar': (0, 240),
            'ego': (240, 249),
            'vehicles': (249, 269),
            'waypoints': (269, 299),
            'lane': (299, 307)
        }
        
        # 验证状态维度是否匹配
        expected_dim = 307  # 240+9+20+30+8
        if state_dim != expected_dim:
            print(f"Warning: State dimension {state_dim} doesn't match expected {expected_dim}")
            # 如果维度不匹配，调整模态划分
            self._adjust_modalities(state_dim)
        
        self.num_modalities = len(self.modalities)
        
        # 注意力机制 - 减少参数数量
        self.attention_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_modalities),
            nn.Softmax(dim=1)
        )
        
    def _adjust_modalities(self, state_dim):
        """调整模态划分以适应实际状态维度"""
        if state_dim < 240:
            # 如果状态维度小于240，只保留lidar模态
            self.modalities = {'state': (0, state_dim)}
        elif state_dim < 249:
            # lidar + 部分ego状态
            self.modalities = {
                'lidar': (0, 240),
                'ego': (240, state_dim)
            }
        elif state_dim < 269:
            # lidar + ego + 部分车辆信息
            self.modalities = {
                'lidar': (0, 240),
                'ego': (240, 249),
                'vehicles': (249, state_dim)
            }
        elif state_dim < 299:
            # lidar + ego + vehicles + 部分路径点
            self.modalities = {
                'lidar': (0, 240),
                'ego': (240, 249),
                'vehicles': (249, 269),
                'waypoints': (269, state_dim)
            }
        else:
            # 默认情况，保持原划分但调整最后一个模态的结束位置
            self.modalities = {
                'lidar': (0, 240),
                'ego': (240, 249),
                'vehicles': (249, 269),
                'waypoints': (269, 299),
                'lane': (299, state_dim)
            }
        
    def forward(self, x):
        # 计算模态注意力权重
        attention_weights = self.attention_net(x)  # (batch_size, num_modalities)
        
        # 应用注意力权重到不同模态
        modality_features = []
        for i, (name, (start, end)) in enumerate(self.modalities.items()):
            if i < attention_weights.size(1):  # 确保不超出注意力权重范围
                modality_feat = x[:, start:end]
                # 应用对应的注意力权重
                weight = attention_weights[:, i:i+1]  # 保持维度以便广播
                modality_features.append(modality_feat * weight)
            else:
                # 如果模态数量超过注意力权重维度，直接使用原始特征
                modality_features.append(x[:, start:end])
        
        return torch.cat(modality_features, dim=1)


class StateActionAttention(nn.Module):
    """
    状态-动作交叉注意力模块
    计算状态和动作之间的交叉注意力，捕捉它们之间的交互关系
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128, num_heads=2):  # 减少注意力头数
        super(StateActionAttention, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert self.head_dim * num_heads == hidden_dim, "hidden_dim必须被num_heads整除"
        
        # 状态和动作的投影层
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 层归一化
        self.norm = nn.LayerNorm(hidden_dim)
        
    def attention(self, query, key, value):
        # query, key, value shape: (batch_size, seq_len, hidden_dim)
        batch_size, seq_len, _ = query.size()
        
        # 重塑为多头形式
        query = query.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        
        # 应用注意力权重
        output = torch.matmul(attn_weights, value)
        
        # 重塑回原始形状
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        
        return output
        
    def forward(self, state, action):
        # state shape: (batch_size, state_dim)
        # action shape: (batch_size, action_dim)
        
        # 投影到隐藏维度
        state_proj = self.state_proj(state).unsqueeze(1)  # (batch_size, 1, hidden_dim)
        action_proj = self.action_proj(action).unsqueeze(1)  # (batch_size, 1, hidden_dim)
        
        # 计算交叉注意力
        # 使用状态作为query，动作作为key和value
        attended = self.attention(state_proj, action_proj, action_proj)
        
        # 残差连接和层归一化
        output = self.norm(state_proj + attended)
        
        # 输出投影
        output = self.output_proj(output).squeeze(1)  # (batch_size, hidden_dim)
        
        return output


class MLP(nn.Module):
    """
    MLP模型 - 减少网络深度和复杂度，保留核心功能
    用于扩散模型中的去噪网络，预测给定状态和时间步下的动作
    """
    def __init__(self,
                 state_dim,
                 action_dim,
                 device,
                 t_dim=16,
                 hidden_dim=256,  
                 n_layers=3,  # 从5层减少到3层
                 use_modality_attention=True):

        super(MLP, self).__init__()
        self.device = device
        self.use_modality_attention = use_modality_attention

        # 时间嵌入网络 - 将时间步编码为高维特征
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.Mish(),
            nn.Linear(t_dim * 2, t_dim),
        )

        input_dim = state_dim + action_dim + t_dim
        
        # 添加模态注意力模块
        if self.use_modality_attention:
            self.modality_attention = ModalityAttention(state_dim, hidden_dim)
        
        # 网络架构
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # 减少隐藏层数量
        self.hidden_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(n_layers):
            self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        # 处理层
        self.process_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Mish(),
        )
        
        # 最终输出层
        self.final_layer = nn.Linear(hidden_dim // 2, action_dim)

    def forward(self, x, time, state):
        # 获取时间嵌入
        t = self.time_mlp(time)
        
        # 应用模态注意力到状态特征
        if self.use_modality_attention:
            state = self.modality_attention(state)
            
        # 拼接噪声动作、时间嵌入和状态特征
        x = torch.cat([x, t, state], dim=1)
        
        # 输入处理与归一化
        x = self.input_layer(x)
        x = self.input_norm(x)
        x = F.mish(x)
        
        # 处理隐藏层
        for i, (layer, norm) in enumerate(zip(self.hidden_layers, self.layer_norms)):
            x = layer(x)
            x = norm(x)
            x = F.mish(x)
        
        #处理层
        x = self.process_layer(x)
        
        # 最终输出
        return self.final_layer(x)


class Critic(nn.Module):
    """
    Critic网络 - 减少复杂度，保留核心功能
    用于Q学习，评估状态-动作对的价值
    """
    def __init__(self, state_dim, action_dim, use_attention=True):
        super(Critic, self).__init__()
        input_dim = state_dim + action_dim
        self.use_attention = use_attention

        # 注意力机制
        if self.use_attention:
            # 状态-动作交叉注意力
            self.state_action_attention = StateActionAttention(
                state_dim=state_dim, 
                action_dim=action_dim, 
                hidden_dim=128,
                num_heads=2
            )
            
            # 注意力输出投影层
            self.attention_proj = nn.Linear(128 + input_dim, input_dim)
            self.attention_norm = nn.LayerNorm(input_dim)

        # Q1网络 - 减少层数和参数
        self.q1_layers = nn.ModuleList([
            nn.Linear(input_dim, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
        ])
        self.q1_norms = nn.ModuleList([
            nn.LayerNorm(256),
            nn.LayerNorm(128),
            nn.LayerNorm(64),
        ])
        self.q1_output = nn.Linear(64, 1)

        # Q2网络相同结构
        self.q2_layers = nn.ModuleList([
            nn.Linear(input_dim, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
        ])
        self.q2_norms = nn.ModuleList([
            nn.LayerNorm(256),
            nn.LayerNorm(128),
            nn.LayerNorm(64),
        ])
        self.q2_output = nn.Linear(64, 1)

        self.activation = nn.Mish()

    def forward(self, state, action):
        # 拼接状态和动作
        x = torch.cat([state, action], dim=-1)
        
        # 应用注意力机制
        if self.use_attention:
            # 应用状态-动作交叉注意力
            x_cross = self.state_action_attention(state, action)
            
            # 合并原始特征和注意力输出
            x_combined = torch.cat([x, x_cross], dim=-1)
            x_combined = self.attention_proj(x_combined)
            
            # 残差连接和归一化
            x = self.attention_norm(x + x_combined)
        
        # Q1网络前向传播
        q1 = x
        for layer, norm in zip(self.q1_layers, self.q1_norms):
            q1 = layer(q1)
            q1 = norm(q1)
            q1 = self.activation(q1)
        q1 = self.q1_output(q1)
        
        # Q2网络前向传播
        q2 = x
        for layer, norm in zip(self.q2_layers, self.q2_norms):
            q2 = layer(q2)
            q2 = norm(q2)
            q2 = self.activation(q2)
        q2 = self.q2_output(q2)
        
        return q1, q2

    def q1(self, state, action):
        # 仅返回Q1网络的输出，用于Critic更新
        x = torch.cat([state, action], dim=-1)
        
        # 应用注意力机制
        if self.use_attention:
            # 应用状态-动作交叉注意力
            x_cross = self.state_action_attention(state, action)
            
            # 合并原始特征和注意力输出
            x_combined = torch.cat([x, x_cross], dim=-1)
            x_combined = self.attention_proj(x_combined)
            
            # 残差连接和归一化
            x = self.attention_norm(x + x_combined)
        
        # Q1网络前向传播
        q1 = x
        for layer, norm in zip(self.q1_layers, self.q1_norms):
            q1 = layer(q1)
            q1 = norm(q1)
            q1 = self.activation(q1)
        q1 = self.q1_output(q1)
        
        return q1

    def q_min(self, state, action):
        # 返回两个Q网络中的最小值，用于目标值计算
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)
