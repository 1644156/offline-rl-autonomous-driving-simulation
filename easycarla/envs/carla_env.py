from __future__ import division

import math

import numpy as np
import random
import time
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import carla

class CarlaEnv(gym.Env):
    """
    CARLA仿真环境类
    实现了与CARLA模拟器的交互，用于自动驾驶训练和评估
    支持多传感器数据采集、车辆控制、交通管理等功能
    """
    def __init__(self, params):
        # 初始化传感器和状态变量
        self.collision_sensor = None  # 碰撞传感器
        self.lidar_sensor = None      # 激光雷达传感器
        self._is_collision = False    # 碰撞状态标志
        self._is_off_road = False     # 驶离道路状态标志
        self.off_road_counter = 0     # 驶离道路计数器
        
        # 从参数中加载环境配置
        self.number_of_vehicles = params['number_of_vehicles']
        self.number_of_walkers = params['number_of_walkers']
        self.dt = params['dt']
        self.max_time_episode = params['max_time_episode']
        self.max_waypoints = params['max_waypoints']
        self.visualize_waypoints = params['visualize_waypoints']
        self.desired_speed = params['desired_speed']
        self.max_ego_spawn_times = params['max_ego_spawn_times']
        self.view_mode = params['view_mode']
        self.traffic = params['traffic']
        self.lidar_max_range = params['lidar_max_range']
        self.max_nearby_vehicles = params['max_nearby_vehicles']
        self.surrounding_vehicle_spawned_randomly = params['surrounding_vehicle_spawned_randomly']
        
        # 定义观察空间和动作空间
        self.observation_space = spaces.Dict({
            'lidar': spaces.Box(low=0.0, high=1.0, shape=(240,), dtype=np.float32),           # 激光雷达数据
            'ego_state': spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32),  # 主车状态
            'nearby_vehicles': spaces.Box(low=-np.inf, high=np.inf, shape=(self.max_nearby_vehicles * 4,), dtype=np.float32),  # 附近车辆信息
            'waypoints': spaces.Box(low=-np.inf, high=np.inf, shape=(self.max_waypoints * 3,), dtype=np.float32),  # 路径点信息
            'lane_info': spaces.Box(low=0.0, high=np.inf, shape=(2,), dtype=np.float32),      # 车道信息
        })
        # 动作空间：[油门, 转向, 刹车]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32)
        )

        # 连接CARLA服务器
        print('正在连接Carla服务器...')
        client = carla.Client('localhost', params['port'])
        client.set_timeout(10.0)
        try:
            self._server_version = client.get_server_version()
            print(f"CARLA服务器版本: {self._server_version}")
        except Exception:
            self._server_version = None
        try:
            self._python_api_version = getattr(carla, '__version__', None)
            if self._python_api_version:
                print(f"CARLA Python API版本: {self._python_api_version}")
        except Exception:
            self._python_api_version = None
        
        # 加载世界地图并设置天气
        self.world = client.load_world(params['town'])
        self.world.set_weather(carla.WeatherParameters.ClearNoon)
        print('连接已建立!')

        # 获取地图上所有预定义的车辆生成点
        self.vehicle_spawn_points = list(self.world.get_map().get_spawn_points())
        # 准备用于行人（步行者）的生成点列表
        self.walker_spawn_points = []
        # 为指定数量的行人随机生成生成点
        for i in range(self.number_of_walkers):
            spawn_point = carla.Transform()  # 创建一个空的变换对象
            # 尝试从环境中获取一个可导航的随机位置
            loc = self.world.get_random_location_from_navigation()
            # 如果找到有效位置，则将其用作行人的生成点
            if loc is not None:
                spawn_point.location = loc
                self.walker_spawn_points.append(spawn_point)

        # 创建主车蓝图
        self.ego_bp = self._create_vehicle_bluepprint(params['ego_vehicle_filter'], color='255,0,0')

        # 初始化碰撞传感器相关变量
        self.collision_hist = []
        self.collision_hist_l = 1
        self.collision_bp = self.world.get_blueprint_library().find('sensor.other.collision')

        # 初始化激光雷达传感器相关变量
        self.lidar_data = None  # 占位符，用于存储传入的激光雷达数据
        self.lidar_height = 0.8  # 激光雷达在车辆上的安装高度（米）
        # 使用变换（仅在Z方向平移）设置激光雷达传感器的位置
        self.lidar_trans = carla.Transform(carla.Location(x=0.0, z=self.lidar_height))
        # 从Carla的传感器库中获取激光雷达蓝图
        self.lidar_bp = self.world.get_blueprint_library().find('sensor.lidar.ray_cast')
        # 设置激光雷达属性
        self.lidar_bp.set_attribute('channels', '1')  # 使用1通道进行平面360°水平扫描
        self.lidar_bp.set_attribute('range', '50')  # 最大激光雷达范围（米）
        self.lidar_bp.set_attribute('rotation_frequency', '10')  # 每秒完整360°旋转次数
        self.lidar_bp.set_attribute('points_per_second', '10000')  # 每秒生成的总点数
        self.lidar_bp.set_attribute('upper_fov', '0')  # 上和下FOV都为0，用于平面水平扫描
        self.lidar_bp.set_attribute('lower_fov', '0')

        # 设置世界模拟参数
        self.settings = self.world.get_settings()  # 获取当前世界设置
        self.settings.fixed_delta_seconds = self.dt  # 设置物理模拟步长（秒）
                                                      # 这确保了模拟更新的时间间隔一致

        # 初始化步数计数器
        self.reset_step = 0
        self.total_step = 0

        # 初始化交叉路口平滑过渡的前一路径点
        self._prev_waypoint = None
        self._intersection_lock_active = False
        self._intersection_lock_choice = None
        self._intersection_entry_yaw = None
        self._intersection_unlock_count = 0

        # 交通灯检测属性
        self._last_red_light_detected = False
        self._red_light_detection_cooldown = 0
        self._traffic_light_history = []

        # 紧急制动状态标志
        self._is_emergency_braking = False

    def reset(self, seed=None, options=None):
        """
        重置环境到初始状态
        清除所有 actors，重新生成车辆和行人，放置 ego 车辆，并初始化传感器
        
        Args:
            seed: 随机种子，用于可重复性
            options: 额外的重置选项
            
        Returns:
            obs: 初始观察值
            info: 包含额外信息的字典
        """
        # 设置随机种子以确保可重复性
        if seed is not None:
            self.np_random, seed = seeding.np_random(seed)

        # 如果碰撞传感器存在，则停止并销毁
        if self.collision_sensor is not None:
            try:
                self.collision_sensor.stop()
                self.collision_sensor.destroy()
            except:
                pass
            self.collision_sensor = None

        # 如果激光雷达传感器存在，则停止并销毁
        if self.lidar_sensor is not None:
            try:
                self.lidar_sensor.stop()
                self.lidar_sensor.destroy()
            except:
                pass
            self.lidar_sensor = None

        # 重置碰撞和离路状态标志
        self._is_collision = False
        self._is_off_road = False

        self._set_synchronous_mode(False)  # 切换回异步模式
        self._clear_all_actors([
            'sensor.other.collision',
            'sensor.lidar.ray_cast',
            'sensor.camera.rgb',
            'vehicle.*',
            'controller.ai.walker',
            'walker.*'
        ])  # 从世界中移除所有指定的 actors

        # 生成周围车辆
        random.shuffle(self.vehicle_spawn_points)
        count = self.number_of_vehicles
        self.spawned_vehicles = []
        self.used_spawn_points = []

        if count > 0:
            for spawn_point in self.vehicle_spawn_points:
                vehicle = self._try_spawn_random_vehicle_at(spawn_point, number_of_wheels=[4])
                if vehicle:
                    self.spawned_vehicles.append(vehicle)  # 记录生成的车辆
                    self.used_spawn_points.append(spawn_point)  # 标记生成点为已使用
                    count -= 1
                if count <= 0:
                    break
        # print(f"Surrounding vehicles number is {len(self.spawned_vehicles)}")

        # 生成行人
        random.shuffle(self.walker_spawn_points)
        count = self.number_of_walkers

        if count > 0:
            for spawn_point in self.walker_spawn_points:
                if self._try_spawn_random_walker_at(spawn_point):
                    count -= 1
                if count <= 0:
                    break

        # 尝试随机生成点直到所有行人生成完毕
        while count > 0:
            if self._try_spawn_random_walker_at(random.choice(self.walker_spawn_points)):
                count -= 1

        # 获取 actors 的多边形列表
        # 计算并收集周围车辆和行人的边界多边形（例如，四个角点）
        self.vehicle_polygons = []
        vehicle_poly_dict = self._get_actor_polygons('vehicle.*')
        self.vehicle_polygons.append(vehicle_poly_dict)

        self.walker_polygons = []
        walker_poly_dict = self._get_actor_polygons('walker.*')
        self.walker_polygons.append(walker_poly_dict)

        # 生成 ego 车辆
        ego_spawn_times = 0
        while True:
            if ego_spawn_times > self.max_ego_spawn_times:
                return self.reset(seed, options)  # 如果失败次数过多，重置环境

            # 通过排除附近车辆使用的位置来选择 ego 车辆的生成点
            available_spawn_points = [
                sp for sp in self.vehicle_spawn_points if sp not in self.used_spawn_points
            ]

            if len(available_spawn_points) > 0:
                transform = random.choice(available_spawn_points)  # 选择未被附近车辆使用的生成点
            else:
                transform = random.choice(self.vehicle_spawn_points)  # 回退：使用任何生成点

            # 尝试在选定位置生成 ego 车辆
            if self._try_spawn_ego_vehicle_at(transform):
                break  # 成功生成 ego 车辆
            else:
                ego_spawn_times += 1  # 重试计数器
                time.sleep(0.1)  # 重试前的小延迟

        # 添加碰撞传感器
        self.collision_sensor = self.world.spawn_actor(
            self.collision_bp,
            carla.Transform(),  # 附加到 ego 车辆的中心（无偏移）
            attach_to=self.ego
        )

        # 开始监听碰撞事件
        self.collision_sensor.listen(
            lambda event: get_collision_hist(event)  # 当碰撞事件发生时，将事件传递给 get_collision_hist()
        )

        def get_collision_hist(event):
            impulse = event.normal_impulse  # 获取碰撞冲量（3D向量）
            intensity = np.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)  # 计算碰撞强度（向量范数）
            self.collision_hist.append(intensity)  # 记录碰撞强度
            if len(self.collision_hist) > self.collision_hist_l:
                self.collision_hist.pop(0)  # 只保留最新的碰撞记录（FIFO）

        # 初始化碰撞历史列表
        # 在每个回合后清除碰撞历史，因为在 gym-carla 设置中，
        # 碰撞通常会触发回合终止和重置。
        self.collision_hist = []

        # 添加激光雷达传感器
        self.lidar_sensor = self.world.spawn_actor(self.lidar_bp, self.lidar_trans, attach_to=self.ego)
        self.lidar_sensor.listen(lambda data: get_lidar_data(data))
        def get_lidar_data(data):
            self.lidar_data = data

        # 更新时间步
        self.time_step = 1  # 表示新回合已开始
        self.reset_step += 1  # 计算已重置的次数

        # 重置交叉路口平滑过渡的前一路径点
        self._prev_waypoint = None

        # 重置交叉路口处理的路径点历史
        self._waypoints_history = []
        self._intersection_lock_active = False
        self._intersection_lock_choice = None
        self._intersection_entry_yaw = None
        self._intersection_unlock_count = 0

        # 重置交通灯检测属性
        self._last_red_light_detected = False
        self._red_light_detection_cooldown = 0
        self._traffic_light_history = []

        # 重置紧急制动状态标志
        self._is_emergency_braking = False

        # 为所有周围车辆启用自动驾驶
        for vehicle in self.spawned_vehicles:
            vehicle.set_autopilot()

        self._set_synchronous_mode(True)  # 切换到同步模式进行模拟
        self.world.tick()  # 将模拟推进一个时间步

        obs = self._get_obs()  # 重置后返回初始观察值
        info = {
            'is_collision': self._is_collision,
            'is_off_road': self._is_off_road
        }

        return obs, info

    def step(self, action):
        """
        执行一步模拟
        
        Args:
            action: 动作向量 [油门, 转向, 刹车]
            
        Returns:
            obs: 观察值
            reward: 奖励值
            terminated: 是否终止（碰撞、离路等）
            truncated: 是否截断（超时）
            info: 额外信息字典
        """
        throttle = float(np.clip(action[0], 0.0, 1.0))
        steer    = float(np.clip(action[1], -1.0, 1.0))
        brake    = float(np.clip(action[2], 0.0, 1.0))

        # 紧急制动机制：检查前方车辆是否太近
        ego_transform = self.ego.get_transform()
        ego_velocity = self.ego.get_velocity()
        speed = math.sqrt(ego_velocity.x**2 + ego_velocity.y**2)

        # 检查前方车辆
        vehicle_list = self.world.get_actors().filter('vehicle.*')
        min_distance = float('inf')
        relative_speed = 0.0  # 接近时为正，远离时为负

        for vehicle in vehicle_list:
            if vehicle.id != self.ego.id:
                vehicle_transform = vehicle.get_transform()
                vehicle_location = vehicle_transform.location
                ego_location = ego_transform.location

                # 转换到 ego 车辆坐标系
                dx = vehicle_location.x - ego_location.x
                dy = vehicle_location.y - ego_location.y

                # 转换到 ego 车辆的坐标系
                cos_theta = math.cos(math.radians(ego_transform.rotation.yaw))
                sin_theta = math.sin(math.radians(ego_transform.rotation.yaw))
                local_x = dx * cos_theta + dy * sin_theta
                local_y = -dx * sin_theta + dy * cos_theta

                # 检查车辆是否在前方且在检测范围内
                if 0 < local_x < 50.0 and abs(local_y) < 2.5:
                    if local_x < min_distance:
                        min_distance = local_x

                        # 计算相对速度（接近时为正）
                        vehicle_velocity = vehicle.get_velocity()
                        vehicle_speed = math.sqrt(vehicle_velocity.x**2 + vehicle_velocity.y**2)

                        # 将速度投影到连接两辆车的直线上
                        ego_vx = ego_velocity.x * cos_theta + ego_velocity.y * sin_theta
                        vehicle_vx = vehicle_velocity.x * cos_theta + vehicle_velocity.y * sin_theta
                        relative_speed = ego_vx - vehicle_vx  # 接近时为正

        # 更保守的紧急制动，考虑相对速度
        # 基础距离：最小8米，否则使用2.5秒规则
        emergency_distance = max(8.0, speed * 2.5)

        # 根据相对速度调整 - 如果快速接近，需要更多距离
        if relative_speed > 0:  # 接近
            # 添加反应时间缓冲（0.5秒）并增加跟车距离
            emergency_distance = max(emergency_distance, relative_speed * 3.0)

        # 如果离前方车辆太近，应用紧急制动
        is_vehicle_emergency_braking = False
        if min_distance < emergency_distance:
            brake = 1.0  # 完全制动
            throttle = 0.0  # 无油门
            is_vehicle_emergency_braking = True
            print(f"紧急制动已激活! 距离: {min_distance:.2f}米, 阈值: {emergency_distance:.2f}米, 相对速度: {relative_speed:.2f}米/秒")

        # 交通灯检测和响应
        traffic_light_info = self._detect_traffic_light()
        is_red_light_emergency_braking = False
        if traffic_light_info['is_relevant'] and traffic_light_info['state'] == 'RED' and traffic_light_info['distance'] < 50.0:
            # 对红灯应用紧急制动
            brake = 1.0  # 完全制动
            throttle = 0.0  # 无油门
            is_red_light_emergency_braking = True
            print(f"检测到红灯! 距离: {traffic_light_info['distance']:.2f}米, 状态: {traffic_light_info['state']}")

        # 如果任一条件满足，设置紧急制动标志
        self._is_emergency_braking = is_vehicle_emergency_braking or is_red_light_emergency_braking

        # 应用控制
        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        self.ego.apply_control(control)

        self.world.tick()

        # 设置观察者（相机）视角
        spectator = self.world.get_spectator()
        transform = self.ego.get_transform()
        if self.view_mode == 'top':
            # 俯视图（鸟瞰）
            spectator.set_transform(
                carla.Transform(
                    transform.location + carla.Location(z=40),
                    carla.Rotation(pitch=-90)
                )
            )
        elif self.view_mode == 'follow':
            # Follow view (behind and above the ego vehicle)
            cam_location = transform.transform(carla.Location(x=-6.0, z=3.0))  # 6 meters behind, 3 meters above
            cam_rotation = carla.Rotation(pitch=-10, yaw=transform.rotation.yaw, roll=0)
            spectator.set_transform(carla.Transform(cam_location, cam_rotation))

        # 更新时间步
        self.time_step += 1
        self.total_step += 1

        obs = self._get_obs()
        terminated = self._terminal()
        truncated = self.time_step > self.max_time_episode  # 使用truncated表示时间限制
        reward = self._get_reward(obs, terminated or truncated)
        cost = self._get_cost(obs)

        # 状态信息
        info = {
          'is_collision': self._is_collision,
          'is_off_road': self._is_off_road,
          'cost': cost
        }

        return obs, reward, terminated, truncated, info

    def _create_vehicle_bluepprint(self, actor_filter, color=None, number_of_wheels=[4]):
        """
        根据给定的过滤器和车轮数创建车辆蓝图。

        Args:
            actor_filter (str): 用于选择车辆类型的过滤字符串，例如'vehicle.lincoln*'
                                ('*'匹配一系列型号)。
            color (str, optional): 期望的车辆颜色。如果为None，则随机选择。
            number_of_wheels (list): 可接受的车轮数列表（默认为[4]）。

        Returns:
            bp (carla.ActorBlueprint): 符合条件的随机选择的蓝图。
        """
        # 获取所有匹配actor过滤器的蓝图
        blueprints = self.world.get_blueprint_library().filter(actor_filter)
        blueprint_library = []

        # 根据车轮数进一步过滤蓝图
        # 将number_of_wheels保持为列表使其灵活匹配多种类型（例如，汽车、卡车）
        for nw in number_of_wheels:
            blueprint_library += [x for x in blueprints if int(x.get_attribute('number_of_wheels')) == nw]

        # 从过滤的列表中随机选择一个蓝图
        bp = random.choice(blueprint_library)

        # 设置车辆颜色
        if bp.has_attribute('color'):
            if not color:
                color = random.choice(bp.get_attribute('color').recommended_values)
            bp.set_attribute('color', color)

        return bp

    def _set_synchronous_mode(self, synchronous=True):
        """
        设置或取消仿真同步模式
        
        Args:
            synchronous (bool): 
                True - 启用同步模式（服务器等待客户端每帧完成）
                False - 禁用同步模式，以异步模式运行（默认为True）
        """
        self.settings.synchronous_mode = synchronous  # 设置同步模式
        self.world.apply_settings(self.settings)  # 将更新的设置应用到世界

    def _try_spawn_random_vehicle_at(self, transform, number_of_wheels=[4]):
        """
        尝试在指定位置生成周围车辆

        Args:
            transform (carla.Transform): 车辆应该生成的位置和方向
            number_of_wheels (list): 车辆蓝图可接受的车轮数
            random_vehicle (bool):
                False - 使用蓝色特斯拉Model 3
                True - 随机选择车辆模型和颜色（默认）

        Returns:
            carla.Actor or None: 如果成功生成则返回车辆actor，否则返回None
        """
        if self.surrounding_vehicle_spawned_randomly:
            # 随机选择任何车辆蓝图
            blueprint = self._create_vehicle_bluepprint('vehicle.*', number_of_wheels=number_of_wheels)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
        else:
            # 固定：蓝色特斯拉Model 3
            blueprint = self._create_vehicle_bluepprint('vehicle.tesla.model3', color='0,0,255', number_of_wheels=number_of_wheels)

        blueprint.set_attribute('role_name', 'autopilot')  # 设置车辆为自动驾驶模式

        # 尝试生成车辆
        vehicle = self.world.try_spawn_actor(blueprint, transform)

        return vehicle if vehicle is not None else None

    def _try_spawn_random_walker_at(self, transform):
        """
        尝试在指定位置使用随机蓝图生成行人

        Args:
            transform (carla.Transform): 行人应该生成的位置和方向

        Returns:
            Bool: 如果生成成功返回True，否则返回False
        """
        # 随机选择一个行人蓝图
        walker_bp = random.choice(self.world.get_blueprint_library().filter('walker.*'))

        # 使行人可受碰撞影响（非无敌状态）
        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'false')

        # 尝试生成行人actor
        walker_actor = self.world.try_spawn_actor(walker_bp, transform)

        if walker_actor is not None:
            # 为行人生成控制器
            walker_controller_bp = self.world.get_blueprint_library().find('controller.ai.walker')
            walker_controller_actor = self.world.spawn_actor(walker_controller_bp, carla.Transform(), walker_actor)

            # 启动控制器来控制行人
            walker_controller_actor.start()

            # 让行人移动到随机位置
            walker_controller_actor.go_to_location(self.world.get_random_location_from_navigation())

            # 设置随机行走速度，在1 m/s到2 m/s之间（默认为1.4 m/s）
            walker_controller_actor.set_max_speed(1 + random.random())

            return True  # 生成和初始化成功

        return False  # 生成失败

    def _try_spawn_ego_vehicle_at(self, transform):
        """
        尝试在指定位置生成ego车辆
    
        Args:
            transform (carla.Transform): 目标位置和方向
    
        Returns:
            Bool: 如果生成成功返回True，否则返回False
        """
        vehicle = None
        overlap = False
    
        # 检查ego位置是否与周围车辆重叠
        for idx, poly in self.vehicle_polygons[-1].items():  # 使用.items()遍历字典的键和值
            poly_center = np.mean(poly, axis=0)
            ego_center = np.array([transform.location.x, transform.location.y])
            dis = np.linalg.norm(poly_center - ego_center)
    
            if dis > 8:
                continue
            else:
                overlap = True
                break
    
        # 如果没有重叠，尝试生成ego车辆
        if not overlap:
            vehicle = self.world.try_spawn_actor(self.ego_bp, transform)
    
        if vehicle is not None:
            self.ego = vehicle
            return True
    
        return False

    def _get_actor_polygons(self, filt):
        """
        获取actor的边界框多边形
    
        Args:
            filt: 用于指示我们要查看哪种类型actor的过滤器
    
        Returns:
            actor_poly_dict: 包含特定actor边界框的字典
        """
        actor_poly_dict = {}
        for actor in self.world.get_actors().filter(filt): 
            # 获取当前世界中所有满足filt条件的actor，例如vehicle.*或walker.*
            # 注意：self.world.get_actors()检索当前模拟环境中的所有对象（车辆、行人、交通灯等）
    
            # 获取actor的x、y坐标和偏航角
            trans = actor.get_transform() 
            # 获取actor的全局位置(location)和朝向角度(rotation)
    
            x = trans.location.x 
            # x、y是actor的全局坐标
    
            y = trans.location.y
            yaw = trans.rotation.yaw / 180 * np.pi 
            # yaw是朝向角度，单位是度，需要转换为弧度（乘以pi/180）以便后续矩阵计算
    
            # 获取长度和宽度
            bb = actor.bounding_box 
            # 获取"半长"边界框
    
            l = bb.extent.x 
            # x方向的"半长"（从中心到边缘的距离）
    
            w = bb.extent.y
            # y方向的"半宽"（从中心到边缘的距离）
    
            # 在actor的局部坐标系中获取边界框多边形
            # 以车辆中心为原点，建立局部坐标系，列出四个角点：
            # (l, w): 右前角, (l, -w): 右后角, (-l, -w): 左后角, (-l, w): 左前角
            poly_local = np.array([
                [l, w], [l, -w], [-l, -w], [-l, w]
            ]).transpose() 
            # 这里使用transpose()是为了方便后续矩阵操作，
            # 将矩阵从(4,2)格式变为(2,4)格式
    
            # 获取旋转矩阵以转换到全局坐标系
            # 这是一个标准的2D旋转矩阵：用于将点从局部坐标系转换到全局坐标系
            # 旋转矩阵 R = [cosθ  -sinθ]
            #             [sinθ   cosθ]
            R = np.array([
                [np.cos(yaw), -np.sin(yaw)],
                [np.sin(yaw), np.cos(yaw)]
            ])
    
            # 获取全局边界框多边形
            poly = np.matmul(R, poly_local).transpose() + np.repeat([[x, y]], 4, axis=0) 
            # np.matmul(R, poly_local):
            # 通过旋转矩阵将四个角点（在局部坐标系中）转换到全局方向
            # 经过.transpose()后，变为(4,2)格式（每行一个点）
            # + np.repeat([[x,y]],4,axis=0):
            # 为每个点加上车辆/行人的全局位置偏移量
            # 以获得最终全局坐标系中的多边形坐标
    
            actor_poly_dict[actor.id] = poly 
            # 将计算得到的poly（一个4×2数组，全局坐标系中的四个角点）
            # 以actor.id为键存储到actor_poly_dict中
            # 返回后，整个字典结构：
            # {
            # actor_id_1: np.array([[x1,y1],[x2,y2],[x3,y3],[x4,y4]]),
            # actor_id_2: np.array([[x1,y1],[x2,y2],[x3,y3],[x4,y4]]),
            # ...
            # }
    
        return actor_poly_dict

    def _get_obs(self):
        """
        获取当前环境的观察值
        
        Returns:
            obs: 包含各种传感器和状态信息的观察字典
        """
        obs = {}
        
# ========================== 激光雷达特征提取（240维） ==========================
        max_range = self.lidar_max_range  # 设置最大感知距离
        lidar_features = np.full((240,), max_range, dtype=np.float32)  # 初始化所有值为最大距离
    
        # 获取ego姿态
        ego_transform = self.ego.get_transform()
        ego_x = ego_transform.location.x
        ego_y = ego_transform.location.y
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)
    
        # 遍历所有点云
        for detection in self.lidar_data:
            x = detection.point.x
            y = detection.point.y
    
            # 旋转回ego车辆行驶方向（使ego车辆朝向为0度）
            local_x = np.cos(-ego_yaw) * x - np.sin(-ego_yaw) * y
            local_y = np.sin(-ego_yaw) * x + np.cos(-ego_yaw) * y
    
            distance = np.sqrt(local_x**2 + local_y**2)
            angle = np.arctan2(local_y, local_x)  # 范围[-π, π]
            angle_deg = (np.degrees(angle) + 360) % 360  # 映射到[0, 360)
            index = int(angle_deg // 1.5)  # 每个角度区间宽度为1.5度，共240个区间
        
            if index < 240:
                lidar_features[index] = min(lidar_features[index], distance)
    
        # 归一化到[0, 1]
        lidar_features /= max_range
    
        # 存储到观察值中
        obs['lidar'] = lidar_features

# ========================== Ego车辆状态提取 =======================================
        velocity = self.ego.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        angular_velocity = self.ego.get_angular_velocity()
        acceleration = self.ego.get_acceleration()
        
        front_vehicle_distance = 0.0
        relative_speed = 0.0
        
        min_front_distance = 50.0  # 搜索范围阈值 - 从20m增加到50m以获得更好的避碰效果
        vehicle_list = self.world.get_actors().filter('vehicle.*')
        
        for vehicle in vehicle_list:
            if vehicle.id == self.ego.id:
                continue
        
            transform = vehicle.get_transform()
            rel_x = transform.location.x - ego_x
            rel_y = transform.location.y - ego_y
        
            local_x = np.cos(-ego_yaw) * rel_x - np.sin(-ego_yaw) * rel_y
            local_y = np.sin(-ego_yaw) * rel_x + np.cos(-ego_yaw) * rel_y
        
            if 0 < local_x < min_front_distance and abs(local_y) < 2.5:
                d = np.sqrt(local_x**2 + local_y**2)
                if front_vehicle_distance == 0.0 or d < front_vehicle_distance:
                    front_vehicle_distance = d
                    front_speed = vehicle.get_velocity()
                    front_speed_mag = np.sqrt(front_speed.x**2 + front_speed.y**2 + front_speed.z**2)
                    relative_speed = speed - front_speed_mag
        
        ego_state = np.array([
            ego_x,
            ego_y,
            ego_yaw,
            speed,
            angular_velocity.z,
            acceleration.x,
            acceleration.y,
            front_vehicle_distance,
            relative_speed
        ], dtype=np.float32)
        
        obs['ego_state'] = ego_state

# ================ 附近车辆状态提取（最多5辆车，在感知范围内） ===============
        max_vehicles = self.max_nearby_vehicles
        perception_range = self.lidar_max_range
        vehicle_list = self.world.get_actors().filter('vehicle.*')
        
        vehicle_data = []
        for vehicle in vehicle_list:
            if vehicle.id == self.ego.id:
                continue  # 跳过ego车辆本身
        
            transform = vehicle.get_transform()
            x = transform.location.x
            y = transform.location.y
            yaw = np.deg2rad(transform.rotation.yaw)
        
            rel_x = x - ego_x
            rel_y = y - ego_y
        
            distance = np.sqrt(rel_x**2 + rel_y**2)
            if distance > perception_range:
                continue  # 忽略感知范围外的车辆
        
            # 转换为ego中心局部坐标系
            local_x = np.cos(-ego_yaw) * rel_x - np.sin(-ego_yaw) * rel_y
            local_y = np.sin(-ego_yaw) * rel_x + np.cos(-ego_yaw) * rel_y
        
            v = vehicle.get_velocity()
            speed = np.sqrt(v.x**2 + v.y**2 + v.z**2)
        
            vehicle_data.append((distance, [local_x, local_y, yaw - ego_yaw, speed]))
        
        # 按距离排序车辆并选择最近的max_vehicles辆车
        vehicle_data.sort(key=lambda x: x[0])
        nearby_vehicles = [data for _, data in vehicle_data[:max_vehicles]]
        
        # 如果检测到的车辆少于max_vehicles，则用零填充
        while len(nearby_vehicles) < max_vehicles:
            nearby_vehicles.append([0.0, 0.0, 0.0, 0.0])
        
        obs['nearby_vehicles'] = np.array(nearby_vehicles, dtype=np.float32).flatten()

# ========================== 当前参考路径点（最多N个路径点） ==========================
        max_waypoints = self.max_waypoints
        world_map = self.world.get_map()
        anchor_wp = self._prev_waypoint
        curr_wp = world_map.get_waypoint(self.ego.get_location())
        if anchor_wp is not None:
            ax = anchor_wp.transform.location.x
            ay = anchor_wp.transform.location.y
            cx = curr_wp.transform.location.x if curr_wp is not None else ax
            cy = curr_wp.transform.location.y if curr_wp is not None else ay
            dd = np.sqrt((cx - ax) ** 2 + (cy - ay) ** 2)
            waypoint = anchor_wp if dd < 6.0 else curr_wp
        else:
            waypoint = curr_wp
        waypoints_array = np.zeros((max_waypoints, 3), dtype=np.float32)
        
        # 存储前一路径点方向以实现平滑过渡
        prev_direction = None
        if hasattr(self, '_prev_waypoint') and self._prev_waypoint is not None:
            prev_location = self._prev_waypoint.transform.location
            curr_location = waypoint.transform.location
            prev_direction = np.array([curr_location.x - prev_location.x, 
                                      curr_location.y - prev_location.y])
            # 归一化
            norm = np.linalg.norm(prev_direction)
            if norm > 0:
                prev_direction = prev_direction / norm
        
        # 存储路径点历史用于处理路口
        if not hasattr(self, '_waypoints_history'):
            self._waypoints_history = []
        
        approaching_intersection = False
        for j in range(min(5, max_waypoints)):
            if waypoint is not None:
                wp_next = waypoint.next(2.0)
                if wp_next and wp_next[0] and wp_next[0].is_intersection:
                    approaching_intersection = True
                    break
                if wp_next:
                    waypoint = wp_next[0]
        
        # Reset to original waypoint
        waypoint = curr_wp

        if approaching_intersection and not self._intersection_lock_active and waypoint is not None and not waypoint.is_intersection:
            candidates = waypoint.next(2.0)
            if len(candidates) > 1:
                base_yaw = waypoint.transform.rotation.yaw
                desired_wp = None
                best_score = -1e9
                target_dir = None
                if hasattr(self, '_waypoints_history') and len(self._waypoints_history) >= 3:
                    ds = np.array([0.0, 0.0])
                    rws = self._waypoints_history[-3:]
                    for k in range(len(rws) - 1):
                        p1 = rws[k].transform.location
                        p2 = rws[k + 1].transform.location
                        dxy = np.array([p2.x - p1.x, p2.y - p1.y])
                        nrm = np.linalg.norm(dxy)
                        if nrm > 0:
                            ds += dxy / nrm
                    if np.linalg.norm(ds) > 0:
                        target_dir = ds / np.linalg.norm(ds)
                if target_dir is None and self._prev_waypoint is not None:
                    p1 = self._prev_waypoint.transform.location
                    p2 = waypoint.transform.location
                    dxy = np.array([p2.x - p1.x, p2.y - p1.y])
                    nrm = np.linalg.norm(dxy)
                    if nrm > 0:
                        target_dir = dxy / nrm
                for wp in candidates:
                    loc0 = waypoint.transform.location
                    loc1 = wp.transform.location
                    wdir = np.array([loc1.x - loc0.x, loc1.y - loc0.y])
                    nrm = np.linalg.norm(wdir)
                    if nrm > 0:
                        wdir = wdir / nrm
                    align = np.dot(wdir, target_dir) if target_dir is not None else 0.0
                    yaw_diff = wp.transform.rotation.yaw - base_yaw
                    yaw_diff = (yaw_diff + 180.0) % 360.0 - 180.0
                    straight_bonus = -abs(yaw_diff)
                    sc = align * 1.0 + straight_bonus * 0.01
                    if sc > best_score:
                        best_score = sc
                        desired_wp = wp
                if desired_wp is None:
                    desired_wp = candidates[0]
                dyaw = desired_wp.transform.rotation.yaw - base_yaw
                dyaw = (dyaw + 180.0) % 360.0 - 180.0
                if dyaw > 20.0:
                    self._intersection_lock_choice = 'left'
                elif dyaw < -20.0:
                    self._intersection_lock_choice = 'right'
                else:
                    self._intersection_lock_choice = 'straight'
                self._intersection_entry_yaw = base_yaw
                self._intersection_lock_active = True
        
        for i in range(max_waypoints):
            if waypoint is None:
                break
        
            loc = waypoint.transform.location
            yaw = waypoint.transform.rotation.yaw
        
            # Transform waypoint location into ego-centric local coordinates
            local_x = np.cos(-ego_yaw) * (loc.x - ego_x) - np.sin(-ego_yaw) * (loc.y - ego_y)
            local_y = np.sin(-ego_yaw) * (loc.x - ego_x) + np.cos(-ego_yaw) * (loc.y - ego_y)
            yaw_relative = np.deg2rad(yaw) - ego_yaw  # Relative heading
        
            waypoints_array[i] = [local_x, local_y, yaw_relative]
            
            # Store current waypoint for next iteration
            self._prev_waypoint = waypoint
            
            # Update waypoints history for intersection handling
            self._waypoints_history.append(waypoint)
            if len(self._waypoints_history) > 10:  # Keep only last 10 waypoints
                self._waypoints_history.pop(0)
        
            # Move to the next waypoint 2.0 meters ahead
            next_waypoints = waypoint.next(2.0)
            
            if len(next_waypoints) > 1 and waypoint.is_intersection:
                if self._intersection_lock_active and self._intersection_lock_choice is not None and self._intersection_entry_yaw is not None:
                    best_wp = None
                    best_val = -1e9
                    for wp in next_waypoints:
                        yd = wp.transform.rotation.yaw - self._intersection_entry_yaw
                        yd = (yd + 180.0) % 360.0 - 180.0
                        if self._intersection_lock_choice == 'straight':
                            val = -abs(yd)
                        elif self._intersection_lock_choice == 'left':
                            val = yd
                        else:
                            val = -yd
                        if val > best_val:
                            best_val = val
                            best_wp = wp
                    waypoint = best_wp if best_wp is not None else next_waypoints[0]
                else:
                    best_waypoint = None
                    best_score = -1e9
                    td = prev_direction
                    if len(self._waypoints_history) >= 3:
                        rw = self._waypoints_history[-3:]
                        s = np.array([0.0, 0.0])
                        for k in range(len(rw) - 1):
                            a = rw[k].transform.location
                            b = rw[k + 1].transform.location
                            v = np.array([b.x - a.x, b.y - a.y])
                            n = np.linalg.norm(v)
                            if n > 0:
                                s += v / n
                        if np.linalg.norm(s) > 0:
                            td = s / np.linalg.norm(s)
                    for wp in next_waypoints:
                        d = np.array([wp.transform.location.x - loc.x, wp.transform.location.y - loc.y])
                        n = np.linalg.norm(d)
                        if n > 0:
                            d = d / n
                        ali = np.dot(d, td) if td is not None else 0.0
                        lb = 1.0 if wp.lane_type == waypoint.lane_type else 0.8
                        score = ali * 0.8 + lb * 0.2
                        if score > best_score:
                            best_score = score
                            best_waypoint = wp
                    waypoint = best_waypoint if best_waypoint is not None else next_waypoints[0]
            elif next_waypoints:
                waypoint = next_waypoints[0]
            else:
                waypoint = None

            if waypoint is not None and not waypoint.is_intersection and self._intersection_lock_active:
                self._intersection_unlock_count += 1
                if self._intersection_unlock_count >= 3:
                    self._intersection_lock_active = False
                    self._intersection_lock_choice = None
                    self._intersection_entry_yaw = None
                    self._intersection_unlock_count = 0
        
        obs['waypoints'] = waypoints_array.flatten()

# ============================= 车道边界信息 =========================================
        waypoint_center = world_map.get_waypoint(
            self.ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving
        )
        
        if waypoint_center is None:
            # 如果没有找到有效的可行驶车道
            obs['lane_info'] = np.array([0.0, 0.0], dtype=np.float32)
        else:
            lane_width = waypoint_center.lane_width
            ego_location = self.ego.get_location()
            center_location = waypoint_center.transform.location
        
            # 计算ego位置与车道中心线之间的横向偏移
            lateral_offset = np.linalg.norm(
                np.array([
                    ego_location.x - center_location.x,
                    ego_location.y - center_location.y
                ])
            )
        
            obs['lane_info'] = np.array([lane_width, lateral_offset], dtype=np.float32)

# =============================== Visualize current reference waypoints ===============================
        if self.visualize_waypoints:
            for i in range(max_waypoints):
                wx, wy, _ = waypoints_array[i]
        
                # Transform from ego-centric local coordinates to global coordinates
                gx = np.cos(ego_yaw) * wx - np.sin(ego_yaw) * wy + ego_x
                gy = np.sin(ego_yaw) * wx + np.cos(ego_yaw) * wy + ego_y
        
                self.world.debug.draw_point(
                    carla.Location(x=gx, y=gy, z=ego_transform.location.z + 1.0),
                    size=0.1,
                    life_time=0.5,
                    color=carla.Color(0, 255, 0)  # Green points
                )

        return obs

    def _get_reward(self, obs, done):
        """
        计算当前状态的奖励值
        
        Args:
            obs: 当前观察值字典
            done: 是否终止
            
        Returns:
            reward: 计算得到的奖励值
        """
        # 当紧急制动激活时返回0奖励
        if self._is_emergency_braking:
            return 0.0
            
        reward = 0.0
        reward_components = {}  # 跟踪奖励组件用于调试
    
        # 1. 前进行驶奖励（在速度限制内并沿车道方向）
        speed = obs['ego_state'][3]
        if speed <= self.desired_speed:
            forward_reward = 1.0 * speed
        else:
            forward_reward = -1.0 * (speed - self.desired_speed)
        reward += forward_reward
        reward_components['前进奖励'] = forward_reward
    
        # 2. 车道偏离惩罚（惩罚偏离车道中心）- 降低权重
        lane_width, lateral_offset = obs['lane_info']
        lane_deviation_penalty = -0.5 * abs(lateral_offset)  # 从-1.0改为-0.5
        reward += lane_deviation_penalty
        reward_components['车道偏离奖励'] = lane_deviation_penalty
    
        # 3. 平滑驾驶惩罚（横向加速度惩罚）- 降低权重
        a_lat = obs['ego_state'][6]
        smooth_penalty = -0.2 * abs(a_lat)  # 从-0.5改为-0.2
        reward += smooth_penalty
        reward_components['平滑奖励'] = smooth_penalty
    
        # 4. 静止惩罚（如果前方无车辆但ego几乎不动）
        front_distance = obs['ego_state'][7]
        stationary_penalty = 0.0
        if front_distance > 10.0 and speed < 0.1:
            stationary_penalty = -0.5  # 从-1.0改为-0.5
        reward += stationary_penalty
        reward_components['静止惩罚'] = stationary_penalty
    
        # 5. 碰撞惩罚
        collision_penalty = 0.0
        if self._is_collision:
            collision_penalty = -100.0
        reward += collision_penalty
        reward_components['碰撞惩罚'] = collision_penalty
    
        # 6. 离路惩罚
        offroad_penalty = 0.0
        if self._is_off_road:
            offroad_penalty = -100.0
        reward += offroad_penalty
        reward_components['离路惩罚'] = offroad_penalty
        
        # 7. 安全距离奖励/惩罚（新增）- 调整惩罚
        # front_distance是到前方最近车辆的距离
        safe_distance_reward = 0.0
        if front_distance < 100.0:  # 仅当100m内有车辆时考虑
            # 更保守的安全距离计算：max(10.0, speed * 3.0)
            safe_distance = max(10.0, speed * 3.0)  # 从speed * 2.0增加以获得更好的安全边距
            
            if front_distance < safe_distance:
                # 减少跟车太近的惩罚
                distance_penalty = -5.0 * (1.0 - front_distance / safe_distance)  # 从-20.0改为-5.0
                safe_distance_reward += distance_penalty
            elif front_distance < safe_distance * 1.5:
                # 保持良好跟车距离的小奖励
                safe_distance_reward += 1.0
            else:
                # 跟车太远（低效）的很小惩罚
                safe_distance_reward += -0.05  # 从-0.1改为-0.05
        reward += safe_distance_reward
        reward_components['安全距离奖励'] = safe_distance_reward
    
        # 8. 保持在车道中心的正奖励
        center_bonus = 0.0
        if abs(lateral_offset) < 0.5:
            center_bonus = 1.0  # 靠近车道中心的奖励
        reward += center_bonus
        reward_components['中心奖励'] = center_bonus
        
        # 每50步打印一次奖励组件用于调试
        if self.total_step % 999 == 0:
            print(f"奖励组件 步数： {self.total_step}:")
            for key, value in reward_components.items():
                print(f"  {key}: {value:.3f}")
            print(f"  总奖励: {reward:.3f}")
    
        return reward

    def _get_cost(self, obs):
        """
        计算安全强化学习的约束成本
        
        此成本仅用于安全RL设置，不影响奖励函数
        它惩罚碰撞、离路事件和超速行为
        
        Args:
            obs: 当前观察值字典
    
        Returns:
            cost (float): 累积的约束成本
        """
        cost = 0.0
    
        # 1. 碰撞成本
        if self._is_collision:
            cost += 20.0
    
        # 2. 离路成本
        if self._is_off_road:
            cost += 20.0
        
        # 3. 超速成本
        speed = obs['ego_state'][3]
        if speed > self.desired_speed:
            cost += (speed - self.desired_speed) / self.desired_speed  # 成本与超速百分比成正比
    
        return cost

    def _terminal(self):
        """
        检查当前状态是否满足终止条件
        
        Returns:
            bool: 如果满足终止条件返回True，否则返回False
        """
        ego_transform = self.ego.get_transform()
        ego_x = ego_transform.location.x
        ego_y = ego_transform.location.y
    
        # 1. 碰撞终止
        if len(self.collision_hist) > 0:
            self._is_collision = True
            print('检测到碰撞')
            return True
    
        # 4. 检查当前车道是否为可行驶车道
        waypoint = self.world.get_map().get_waypoint(
            self.ego.get_location(),
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )
        if waypoint is None:
            self._is_off_road = True
            print('检测到非可驾驶车道')
            return True
    
        # 5. 检查车辆的朝向是否偏离车道方向过大（> ±90°）
        ego_yaw = self.ego.get_transform().rotation.yaw
        lane_yaw = waypoint.transform.rotation.yaw
        yaw_diff = np.deg2rad(ego_yaw - lane_yaw)
        yaw_diff = np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))  # 归一化到[-π, π]
        if not waypoint.is_intersection:
            if abs(yaw_diff) > np.pi / 2:  # 超过90度偏离（逆向行驶）
                self._is_off_road = True
                print('检测到错误行驶方向')
                return True
    
        # 6. 偏离车道中心过远
        lane_width, lateral_offset = self._get_obs()['lane_info']
        if not waypoint.is_intersection:
            if lateral_offset > lane_width / 2 + 1.0:
                self._is_off_road = True
                print('偏离车道')
                return True
    
        return False

    def _clear_all_actors(self, actor_filters):
        """
        清除（销毁）所有匹配给定过滤器模式的actors
    
        Args:
            actor_filters (list): 过滤器字符串列表，例如['vehicle.*', 'walker.*', 'sensor.*']
        """
        for actor_filter in actor_filters:
            for actor in self.world.get_actors().filter(actor_filter):
                try:
                    # 如果actor是传感器，在销毁前先停止它
                    if 'sensor' in actor.type_id:
                        actor.stop()
                    actor.destroy()
                except:
                    pass  # 忽略销毁过程中的任何错误

    def _detect_traffic_light(self):
        """
        检测相关交通灯及其状态
        
        Returns:
            dict: 包含交通灯信息的字典，包括状态、距离和相关性
        """
        # 初始化默认返回值
        traffic_light_info = {
            'state': 'NONE',
            'distance': float('inf'),
            'is_relevant': False
        }
        
        try:
            # 获取影响ego车辆的交通灯
            traffic_light = self.ego.get_traffic_light()
            
            if traffic_light is not None:
                # 获取交通灯状态
                tl_state = traffic_light.get_state()
                
                # 将CARLA交通灯状态转换为字符串
                if tl_state == carla.TrafficLightState.Red:
                    traffic_light_info['state'] = 'RED'
                elif tl_state == carla.TrafficLightState.Yellow:
                    traffic_light_info['state'] = 'YELLOW'
                elif tl_state == carla.TrafficLightState.Green:
                    traffic_light_info['state'] = 'GREEN'
                
                # 计算到交通灯的距离
                ego_location = self.ego.get_location()
                tl_location = traffic_light.get_location()
                distance = np.linalg.norm(np.array([
                    ego_location.x - tl_location.x,
                    ego_location.y - tl_location.y
                ]))
                traffic_light_info['distance'] = distance
                
                # 确定交通灯是否相关
                # 检查我们是否在路口或接近路口
                waypoint = self.world.get_map().get_waypoint(
                    self.ego.get_location(),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
                
                if waypoint is not None:
                    # 如果满足以下条件，交通灯是相关的：
                    # 1. 我们在路口内
                    # 2. 我们接近路口（50米内）
                    is_in_intersection = waypoint.is_intersection
                    traffic_light_info['is_relevant'] = is_in_intersection or distance < 50.0
                
                # 更新交通灯历史用于调试
                self._traffic_light_history.append({
                    'state': traffic_light_info['state'],
                    'distance': distance,
                    'timestamp': self.total_step
                })
                
                # 只保留最近的历史记录（最近100步）
                if len(self._traffic_light_history) > 100:
                    self._traffic_light_history.pop(0)
                    
                # 调试输出
                print(f"交通灯 - 状态: {traffic_light_info['state']}, "
                      f"距离: {traffic_light_info['distance']:.2f}米, "
                      f"相关性: {traffic_light_info['is_relevant']}")
            
        except Exception as e:
            # 静默处理任何异常以防止环境崩溃
            print(f"Traffic light detection error: {e}")
            pass
        
        return traffic_light_info







    def _predict_driving_direction(self):
        """
        基于路径点预测车辆的行驶方向（直行、左转、右转）
        
        Returns:
            str: 行驶方向 ('STRAIGHT', 'LEFT', 'RIGHT', 或 'UNKNOWN')
        """
        try:
            # 检查是否有足够的路径点历史记录
            if not hasattr(self, '_waypoints_history') or len(self._waypoints_history) < 3:
                return 'UNKNOWN'
            
            # 使用最近的路径点确定方向
            recent_waypoints = self._waypoints_history[-3:]
            
            # 计算方向向量
            directions = []
            for i in range(len(recent_waypoints) - 1):
                wp1 = recent_waypoints[i]
                wp2 = recent_waypoints[i + 1]
                
                if wp1 is not None and wp2 is not None:
                    loc1 = wp1.transform.location
                    loc2 = wp2.transform.location
                    direction = np.array([loc2.x - loc1.x, loc2.y - loc1.y])
                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        directions.append(direction / norm)
            
            # 需要至少两个方向向量来确定转弯
            if len(directions) < 2:
                return 'UNKNOWN'
            
            # 计算平均方向变化
            dir1 = directions[-2]
            dir2 = directions[-1]
            
            # 计算两个方向之间的角度
            dot_product = np.dot(dir1, dir2)
            # 限制点积以避免数值错误
            dot_product = np.clip(dot_product, -1.0, 1.0)
            angle = np.arccos(dot_product)
            
            # 根据叉积确定转弯方向
            cross_product = dir1[0] * dir2[1] - dir1[1] * dir2[0]
            
            # 如果角度很小，表示直行
            if angle < np.deg2rad(10):
                return 'STRAIGHT'
            
            # 如果角度显著，确定左转或右转
            if cross_product > 0:
                return 'LEFT'
            else:
                return 'RIGHT'
                
        except Exception as e:
            print(f"预测行驶方向错误: {e}")
            return 'UNKNOWN'

    def _match_traffic_light_to_direction(self, traffic_light_info):
        """
        将交通灯与车辆行驶方向匹配
        
        Args:
            traffic_light_info (dict): 来自_detect_traffic_light()的交通灯信息
            
        Returns:
            bool: 如果交通灯与当前行驶方向相关返回True，否则返回False
        """
        # 如果交通灯已通过基本检查确定为相关，则返回True
        if traffic_light_info.get('is_relevant', False):
            return True
            
        # 获取预测的行驶方向
        driving_direction = self._predict_driving_direction()
        
        # 目前，我们将所有相关的交通灯视为控制我们路径的灯
        # 更复杂的实现会检查交通灯相对于我们行驶方向的方向
        
        # 打印调试信息
        print(f"行驶方向: {driving_direction}")
        
        # 如果我们有有效的行驶方向预测，则返回True
        return driving_direction in ['STRAIGHT', 'LEFT', 'RIGHT']