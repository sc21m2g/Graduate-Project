"""Optional CARLA simulator adapter."""

import numpy as np
from typing import Dict, Optional, Tuple
import time


class CarlaWrapper:
    
    def __init__(self, config: Optional[Dict] = None):
        try:
            import carla

            self.carla = carla
        except ImportError:
            raise ImportError(
                "carla not installed. Install with: pip install carla\n"
                "Or download from: https://github.com/carla-simulator/carla/releases"
            )
        

        self.host = config.get('host', 'localhost') if config else 'localhost'
        self.port = config.get('port', 2000) if config else 2000
        self.town = config.get('town', 'Town01') if config else 'Town01'
        

        print(f"Connecting to CARLA server at {self.host}:{self.port}...")
        try:
            self.client = self.carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)

            self.world = self.client.get_world()
            if self.world is None:
                raise RuntimeError("Failed to get world from CARLA server")

            if self.town:
                try:
                    self.world = self.client.load_world(self.town)
                except RuntimeError as e:
                    print(f"Warning: Could not load world {self.town}, using current world")
        except RuntimeError as e:
            error_msg = str(e)
            if "time-out" in error_msg or "timeout" in error_msg.lower():
                raise RuntimeError(
                    f"\n{'='*60}\n"
                    f"CARLA服务器连接超时！\n"
                    f"{'='*60}\n"
                    f"请确保CARLA服务器已启动：\n"
                    f"1. 下载CARLA: https://github.com/carla-simulator/carla/releases\n"
                    f"2. 解压并启动服务器：\n"
                    f"   Windows: CarlaUE4.exe\n"
                    f"   Linux: ./CarlaUE4.sh\n"
                    f"3. 确保服务器运行在 {self.host}:{self.port}\n"
                    f"\n或者使用Highway-Env（无需额外配置）：\n"
                    f"   python train_primitives.py --simulator highway\n"
                    f"{'='*60}"
                )
            else:
                raise
        

        self.blueprint_library = self.world.get_blueprint_library()
        

        self.vehicle = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        

        self.vehicle_state = {}
        self.goal_position = None
        self.last_lane = None
        self.collision_occurred = False
        self.red_light_violation = False
        

        self._spawn_vehicle()
        self._setup_sensors()
        

        if config and 'goal_position' in config:
            self.goal_position = config['goal_position']
        else:

            spawn_points = self.world.get_map().get_spawn_points()
            if len(spawn_points) > 1:
                self.goal_position = spawn_points[1].location
            else:
                self.goal_position = self.carla.Location(x=100.0, y=0.0, z=0.5)
    
    def _spawn_vehicle(self):
        try:

            vehicle_bp = self.blueprint_library.filter('vehicle.*')[0]
            

            spawn_points = self.world.get_map().get_spawn_points()
            if len(spawn_points) == 0:
                raise RuntimeError("No spawn points available in the map")
            spawn_point = spawn_points[0]
            

            self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
            if self.vehicle is None:
                raise RuntimeError("Failed to spawn vehicle")
            


        except Exception as e:
            raise RuntimeError(f"Failed to spawn vehicle: {e}")
    
    def _setup_sensors(self):
        if self.vehicle is None:
            raise RuntimeError("Vehicle must be spawned before setting up sensors")
        
        try:

            collision_bp = self.blueprint_library.find('sensor.other.collision')
            if collision_bp is not None:
                self.collision_sensor = self.world.spawn_actor(
                    collision_bp,
                    self.carla.Transform(),
                    attach_to=self.vehicle
                )
                if self.collision_sensor:
                    self.collision_sensor.listen(lambda event: self._on_collision(event))
            

            lane_invasion_bp = self.blueprint_library.find('sensor.other.lane_invasion')
            if lane_invasion_bp is not None:
                self.lane_invasion_sensor = self.world.spawn_actor(
                    lane_invasion_bp,
                    self.carla.Transform(),
                    attach_to=self.vehicle
                )
                if self.lane_invasion_sensor:
                    self.lane_invasion_sensor.listen(lambda event: self._on_lane_invasion(event))
        except Exception as e:
            print(f"Warning: Failed to setup some sensors: {e}")

    
    def _on_collision(self, event):
        self.collision_occurred = True
    
    def _on_lane_invasion(self, event):

        pass
    
    def reset(self) -> Dict:

        spawn_points = self.world.get_map().get_spawn_points()
        spawn_point = spawn_points[0]
        self.vehicle.set_transform(spawn_point)
        

        self.collision_occurred = False
        self.red_light_violation = False
        self.last_lane = self._get_current_lane()
        

        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        
        self.vehicle_state = {
            'x': transform.location.x,
            'y': transform.location.y,
            'vx': velocity.x,
            'vy': velocity.y,
            'heading': transform.rotation.yaw,
            'speed': np.sqrt(velocity.x**2 + velocity.y**2),
        }
        
        return self.vehicle_state
    
    def step(self, action: Dict) -> Dict:

        control = self.carla.VehicleControl(
            throttle=action.get('throttle', 0.0),
            steer=action.get('steer', 0.0),
            brake=action.get('brake', 0.0)
        )
        self.vehicle.apply_control(control)
        

        self.world.tick()
        

        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        
        self.vehicle_state = {
            'x': transform.location.x,
            'y': transform.location.y,
            'vx': velocity.x,
            'vy': velocity.y,
            'heading': transform.rotation.yaw,
            'speed': np.sqrt(velocity.x**2 + velocity.y**2),
        }
        
        self.last_lane = self._get_current_lane()
        
        return self.vehicle_state
    
    def _get_current_lane(self) -> int:
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        return waypoint.lane_id
    
    def get_goal_position(self) -> Tuple[float, float]:
        if isinstance(self.goal_position, self.carla.Location):
            return (self.goal_position.x, self.goal_position.y)
        return self.goal_position
    
    def is_in_intersection(self) -> bool:
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        return waypoint.is_junction
    
    def is_in_parking(self) -> bool:


        return False
    
    def is_on_highway(self) -> bool:

        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())

        return False
    
    def is_in_city(self) -> bool:

        return True
    
    def has_collision(self) -> bool:
        return self.collision_occurred
    
    def violated_red_light(self) -> bool:


        return self.red_light_violation
    
    def get_speed_limit(self) -> Optional[float]:
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())

        return 50.0
    
    def did_lane_change(self) -> bool:
        current_lane = self._get_current_lane()
        if self.last_lane is not None and current_lane != self.last_lane:
            return True
        return False
    
    def did_overtake(self) -> bool:


        return False
    
    def render(self, mode='human'):

        pass
    
    def close(self):
        if self.collision_sensor:
            self.collision_sensor.destroy()
        if self.lane_invasion_sensor:
            self.lane_invasion_sensor.destroy()
        if self.vehicle:
            self.vehicle.destroy()

