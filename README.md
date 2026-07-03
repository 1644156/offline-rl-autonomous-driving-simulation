# 离线强化学习自动驾驶仿真

基于 **CARLA + Gymnasium** 的自动驾驶离线强化学习项目。项目使用专家驾驶数据进行离线训练，先通过行为克隆学习基础驾驶策略，再使用离线 Q-Learning 进行策略优化，并用扩散模型生成连续、平滑的车辆控制动作。

项目目标是在不进行危险在线探索的前提下，训练一个能够在 CARLA Town03 场景中完成道路跟随、避障、交通灯响应和车流交互的自动驾驶决策模型。

## 项目亮点

- **离线训练**：利用专家演示数据训练策略，避免在线强化学习探索阶段的安全风险。
- **BC + QL 两阶段框架**：行为克隆继承专家驾驶能力，Q-Learning 在此基础上进一步优化策略。
- **扩散策略模型**：通过逐步去噪过程生成连续动作，提高驾驶动作平滑性。
- **Actor-Critic 结构**：策略网络负责生成动作，双 Q Critic 负责评估状态-动作价值。
- **CARLA 仿真环境**：封装为 Gymnasium 环境 `carla-v0`，支持车辆、激光雷达、路径点、车道、交通灯等观测。

## 方法流程

![行为克隆与 Q 学习融合方案](assets/readme_slides/slide-09.png)

整体流程分为四步：

1. 使用 CARLA 采集或整理专家驾驶数据，保存为 HDF5 离线数据集。
2. 使用行为克隆训练扩散策略模型，让模型先学会基本驾驶行为。
3. 使用离线 Q-Learning 继续训练 Actor-Critic，提高决策质量。
4. 在 CARLA Town03 场景中加载训练后的模型进行仿真测试。

## 模型结构

![扩散模型网络结构解析](assets/readme_slides/slide-10.png)

策略网络以状态、噪声动作和扩散时间步为输入，结合模态注意力和时间编码预测噪声；Critic 网络以状态和动作为输入，通过状态-动作注意力和双 Q 网络评估动作价值。

状态向量总维度为 `307`：

| 模态 | 维度 | 内容 |
| --- | ---: | --- |
| `ego_state` | 9 | 自车位置、朝向、速度、加速度、前车距离和相对速度 |
| `lane_info` | 2 | 车道宽度、车辆相对车道中心偏移 |
| `lidar` | 240 | 360 度水平激光雷达距离特征 |
| `nearby_vehicles` | 20 | 最多 5 辆附近车辆信息 |
| `waypoints` | 36 | 最多 12 个未来路径点 |

动作空间为 `[throttle, steer, brake]`，分别表示油门、转向和刹车。

## 仿真效果

![Town03 场景性能表现](assets/readme_slides/slide-21.png)

课程实验中，模型在 Town03 场景下取得了以下效果：

- 任务成功率：`92.4%`
- 相比纯 BC 方法提升：约 `15% - 35%`
- 碰撞次数减少：约 `62.5%`
- 在复杂交叉口、信号灯和车流交互场景中保持较平滑轨迹

以上结果来自课程答辩实验，复现时需保持 CARLA 版本、地图、数据集和模型权重一致。

## 项目结构

```text
.
├── easycarla/
│   └── envs/
│       └── carla_env.py              # CARLA Gymnasium 环境
├── example/
│   ├── agents/
│   │   ├── diffusion.py              # 扩散模型
│   │   ├── model.py                  # Actor / Critic 网络
│   │   ├── bc_diffusion.py           # 行为克隆训练
│   │   └── ql_diffusion.py           # 离线 Q-Learning 训练
│   ├── utils/
│   │   ├── dataset_loader.py         # HDF5 数据加载
│   │   └── helpers.py                # EMA、beta schedule、loss 等工具
│   ├── train_expert.py               # 训练 BC 专家模型
│   ├── train_ql_improved.py          # 训练 QL 模型
│   ├── train_pipeline_improved.py    # 完整训练流水线
│   └── run_dql_in_carla_improved.py  # CARLA 仿真运行脚本
├── assets/
├── setup.py
├── requirements.txt
└── 训练过程.txt
```

## 环境配置

推荐环境：

- Python 3.8 - 3.10
- CARLA Simulator
- CUDA GPU

安装 Python 依赖：

```bash
pip install -r requirements.txt
pip install -e .
```

CARLA Python API 需要与本地 CARLA 版本匹配，可通过配置 `PYTHONPATH` 或安装 CARLA 提供的 `.egg/.whl` 完成。

## 数据与权重

项目使用 HDF5 格式的专家数据集和 PyTorch 模型权重。相关文件已发布到 GitHub Releases：

[下载数据集与模型权重](https://github.com/1644156/offline-rl-autonomous-driving-simulation/releases/tag/v1.0.0)

Release 中包含：

- `dataset_expert_only.hdf5.part01`
- `dataset_expert_only.hdf5.part02`
- `dataset_expert_only.hdf5.part03`
- `actor_best.pth`
- `actor_200.pth`
- `critic_200.pth`

下载后请将模型权重放到对应目录：

```text
example/params_bc_improved/actor_best.pth
example/params_offline_dql_improved/actor_200.pth
example/params_offline_dql_improved/critic_200.pth
```

数据集为分卷文件，需要合并为：

```text
example/dataset_expert_only.hdf5
```

Windows 合并命令：

```bat
copy /b dataset_expert_only.hdf5.part01+dataset_expert_only.hdf5.part02+dataset_expert_only.hdf5.part03 dataset_expert_only.hdf5
```

macOS / Linux 合并命令：

```bash
cat dataset_expert_only.hdf5.part01 dataset_expert_only.hdf5.part02 dataset_expert_only.hdf5.part03 > dataset_expert_only.hdf5
```

训练日志中该数据集规模为：

- transitions：`1,108,239`
- observations：`(1108239, 307)`
- actions：`(1108239, 3)`

## 训练

进入 `example` 目录后运行完整训练流程：

```bash
cd example
python train_pipeline_improved.py --data_path ./dataset_expert_only.hdf5
```

也可以分阶段训练：

```bash
python train_expert.py --data_path ./dataset_expert_only.hdf5 --save_dir ./params_bc_improved

python train_ql_improved.py \
  --data_path ./dataset_expert_only.hdf5 \
  --expert_model_path ./params_bc_improved/actor_best.pth \
  --save_dir ./params_offline_dql_improved
```

完整训练日志可参考 `训练过程.txt`。

## 运行仿真

先启动 CARLA Server，默认端口为 `2000`，然后运行：

```bash
cd example
python run_dql_in_carla_improved.py
```

默认仿真配置：

- 地图：`Town03`
- 周围车辆：`50`
- 主车：`vehicle.tesla.model3`
- 期望速度：`8 m/s`
- 视角：`follow`

## 后续改进方向

- 在更多地图、天气和交通密度下测试模型泛化能力。
- 优化扩散采样步数，提高实时推理速度。
- 改进数据加载方式，降低大规模 HDF5 数据集的内存占用。
- 增加更完整的评估脚本，自动统计成功率、碰撞率、平均奖励和轨迹平滑性。

## 致谢

本项目为课程答辩项目，感谢指导教师与团队成员在数据采集、模型训练和 CARLA 仿真测试中的支持。
- [vsllm](https://vsllm.com) - 模型支持
