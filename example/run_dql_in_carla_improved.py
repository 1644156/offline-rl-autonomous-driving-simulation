import os
os.environ["KMP_DUPLICATE_LIB_OK"] = 'True'
import gymnasium as gym
import easycarla
import numpy as np
import torch
import time

from agents.ql_diffusion import Diffusion_QL

# ===================== 辅助函数 =====================
def convert_obs_dict_to_vector(obs_dict):
    """
    将观测字典转换为扁平化的状态向量
    包含自车状态、车道信息、激光雷达、附近车辆和路径点信息
    """
    return np.concatenate([
        obs_dict['ego_state'],        # 9维 - 自车状态信息
        obs_dict['lane_info'],        # 2维 - 车道信息
        obs_dict['lidar'],             # 240维 - 激光雷达数据
        obs_dict['nearby_vehicles'],   # 20维 - 附近车辆信息
        obs_dict['waypoints']          # 36维 - 路径点信息
    ]).astype(np.float32)

def smooth_action(action, prev_action=None, alpha=0.7):
    """
    应用指数移动平均平滑动作序列
    减少动作突变，提高驾驶稳定性
    """
    if prev_action is None:
        return action
    return alpha * action + (1 - alpha) * prev_action

def clip_action(action, max_action=1.0):
    """
    限制动作范围在有效值域内
    确保控制信号不会超出车辆执行器的物理限制
    """
    return np.clip(action, -max_action, max_action)

# ===================== 环境配置 =====================
# CARLA仿真环境参数设置
carla_params = {
    'number_of_vehicles': 50,        # 环境中车辆数量
    'number_of_walkers': 0,          # 行人数量
    'dt': 0.1,                       # 帧间时间间隔(秒)
    'ego_vehicle_filter': 'vehicle.tesla.model3',  # 主车模型
    'surrounding_vehicle_spawned_randomly': True,   # 周围车辆是否随机生成
    'port': 2000,                    # CARLA服务器连接端口
    'town': 'Town03',                 # 仿真城镇
    'max_time_episode': 1000,        # 每个回合最大时间步
    'max_waypoints': 12,              # 最大路径点数量
    'visualize_waypoints': True,     # 是否可视化路径点
    'desired_speed': 8,               # 期望速度(米/秒)
    'max_ego_spawn_times': 200,      # 主车最大尝试生成次数
    'view_mode' : 'follow',           # 视角模式: 'top'(鸟瞰)或'follow'(第三人称)
    'traffic': 'on',                  # 交通灯状态: 'on'(正常)或'off'(常绿)
    'lidar_max_range': 50.0,          # 激光雷达最大感知范围(米)
    'max_nearby_vehicles': 5,         # 可观测的最大附近车辆数
}

# ===================== 初始化环境 =====================
env = gym.make('carla-v0', params=carla_params)

# ===================== 初始化模型 =====================
# 状态和动作空间维度
state_dim = 307  # 9+2+240+20+36 = 307
action_dim = 3    # [油门, 刹车, 转向]
max_action = 1.0  # 动作值范围
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 初始化改进的扩散Q学习模型
model = Diffusion_QL(
    state_dim=state_dim,
    action_dim=action_dim,
    max_action=max_action,
    device=device,
    discount=0.99,                   # 折扣因子
    tau=0.005,                       # 软更新系数
    eta=1.0,                         # Q学习权重
    beta_schedule='vp',              # 噪声调度方式
    n_timesteps=7                     # 扩散时间步数
)

# ===================== 加载预训练模型 =====================
# 从train_pipeline_improved.py训练的改进模型
model_dir = './params_offline_dql_improved'
model_id = '200'
model.load(model_dir, epoch=model_id)
print(f"成功加载模型 {model_dir} ID {model_id}")

# ===================== 运行多个回合 =====================
num_episodes = 5
episode_rewards = []
episode_steps = []

for episode in range(num_episodes):
    print(f"\n===== 第 {episode + 1}/{num_episodes} 个episode =====")
    obs, info = env.reset()
    done = False
    step = 0
    episode_reward = 0.0
    prev_action = None
    action_history = []

    time.sleep(0.5)

    while not done:
        # 将观测字典转换为状态向量
        obs_vec = convert_obs_dict_to_vector(obs)
        
        # 使用确定性动作选择提高稳定性
        state = torch.FloatTensor(obs_vec.reshape(1, -1)).to(model.device)
        
        # 使用更多重复次数进行动作选择，选择Q值最高的动作而非随机采样
        state_rpt = torch.repeat_interleave(state, repeats=10, dim=0)
        with torch.no_grad():
            actions = model.actor.sample(state_rpt)
            q_values = model.critic_target.q_min(state_rpt, actions).flatten()
            # 选择Q值最高的动作
            best_idx = torch.argmax(q_values)
            action = actions[best_idx].cpu().data.numpy().flatten()
        
        # 限制动作在有效范围内
        action = clip_action(action, max_action)
        
        # 应用动作平滑，使用更高的平滑系数提高稳定性
        action = smooth_action(action, prev_action, alpha=0.9)
        prev_action = action.copy()
        
        # 存储动作历史用于分析
        action_history.append(action.copy())

        try:
            # 执行动作并获取环境反馈
            next_obs, reward, terminated, truncated, info = env.step(action)
            print(f"步骤 {step}: 动作={action}, 奖励={reward:.2f}")
            done = terminated or truncated
        except Exception as e:
            print(f"[错误] Carla 步骤失败: {e}")
            obs, info = env.reset()
            prev_action = None
            action_history = []
            continue

        obs = next_obs
        episode_reward += reward
        step += 1

        time.sleep(0.02)
    
    episode_rewards.append(episode_reward)
    episode_steps.append(step)
    print(f"第 {episode + 1} 个episode 完成. 总奖励: {episode_reward:.2f}, 总步数: {step}")

# 打印统计摘要
print("\n===== 统计摘要 =====")
print(f"平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
print(f"平均步数: {np.mean(episode_steps):.1f} ± {np.std(episode_steps):.1f}")
print(f"最佳episode奖励: {np.max(episode_rewards):.2f}")
print(f"最差episode奖励: {np.min(episode_rewards):.2f}")
