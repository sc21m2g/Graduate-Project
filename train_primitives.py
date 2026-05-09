"""Train low-level primitive policies used by the high-level agents."""

import argparse
import os
try:
    import gymnasium as gym
except ImportError:
    import gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

import os
from envs import AutonomousDrivingEnv

class ProgressCallback(BaseCallback):
    """Print simple primitive-training progress."""
    def __init__(self, total_timesteps, verbose=1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_print = 0
        self.print_freq = max(1000, total_timesteps // 100)
        
    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_print >= self.print_freq:
            progress = (self.num_timesteps / self.total_timesteps) * 100
            print(f"\r[Progress] {self.num_timesteps}/{self.total_timesteps} steps ({progress:.1f}%)", end='', flush=True)
            self.last_print = self.num_timesteps
        return True
    
    def _on_training_end(self) -> None:
        print(f"\n[Complete] Training finished: {self.num_timesteps}/{self.total_timesteps} steps")

class DrivingPrimitiveEnv(gym.Wrapper):
    """Reward wrapper for training one low-level driving primitive."""
    
    OBS_DIM = 20
    DT = 0.1
    
    def __init__(self, env, direction='forward'):
        super().__init__(env)
        self.direction = direction
        self.observation_space = gym.spaces.Box(
            high=np.inf, 
            low=-np.inf, 
            shape=(self.OBS_DIM,)
        )
        self.action_space = self.env.action_space
        self.last_vehicle_pos = None
        
        assert self.direction in ['forward', 'left', 'right', 'accelerate', 'decelerate']
    
    def reset(self, seed=None, options=None):

        result = super().reset(seed=seed, options=options)
        if isinstance(result, tuple):
            ob, info = result
        else:
            ob = result
            info = {}
        self.last_vehicle_pos = self.env.vehicle_state.copy()
        return ob[:self.OBS_DIM], info
    
    def reward_func(self, velocity):
        """Score velocity according to the primitive direction."""
        vx, vy = velocity[0], velocity[1]
        speed = np.sqrt(vx**2 + vy**2)
        
        if self.direction == 'forward':

            reward = vx - 0.05 * np.abs(vy)
        elif self.direction == 'left':

            reward = -0.05 * np.abs(vx) + vy
        elif self.direction == 'right':

            reward = -0.05 * np.abs(vx) - vy
        elif self.direction == 'accelerate':

            reward = speed
        elif self.direction == 'decelerate':

            reward = -speed
        
        return reward
    
    def step(self, action):
        result = self.env.step(action)

        if len(result) == 5:
            ob, original_reward, terminated, truncated, info = result
            env_done = terminated or truncated
        else:

            ob, original_reward, env_done, info = result
            terminated = env_done
            truncated = False
        

        current_pos = self.env.vehicle_state
        if self.last_vehicle_pos:
            dx = current_pos.get('x', 0) - self.last_vehicle_pos.get('x', 0)
            dy = current_pos.get('y', 0) - self.last_vehicle_pos.get('y', 0)
            velocity = np.array([dx / self.DT, dy / self.DT])
        else:
            velocity = np.array([0.0, 0.0])
        
        self.last_vehicle_pos = current_pos.copy()
        
        reward = self.reward_func(velocity)
        return ob[:self.OBS_DIM], reward, terminated, truncated, info

def train_primitive(direction, simulator_type, total_timesteps=1000000, device='cpu'):
    """Train and save one primitive policy."""
    

    base_env = AutonomousDrivingEnv(
        simulator_type=simulator_type,
        max_steps=100
    )
    env = DrivingPrimitiveEnv(base_env, direction=direction)
    env = DummyVecEnv([lambda: env])
    

    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=32,
        n_epochs=5,
        gamma=0.99,
        device=device
    )
    

    save_dir = f'models/primitives/{simulator_type}'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, direction)
    

    eval_base_env = AutonomousDrivingEnv(
        simulator_type=simulator_type,
        max_steps=100
    )
    eval_env_wrapped = DrivingPrimitiveEnv(eval_base_env, direction=direction)
    eval_env = Monitor(eval_env_wrapped)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=max(5000, total_timesteps // 10),
        deterministic=True,
        render=False
    )
    

    print(f"\n{'='*60}")
    print(f"Training primitive: {direction}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    

    progress_callback = ProgressCallback(total_timesteps=total_timesteps)
    

    from stable_baselines3.common.callbacks import CallbackList
    callback = CallbackList([progress_callback, eval_callback])
    

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback
    )
    

    model.save(save_path)
    print(f"Saved model to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulator', type=str, default='highway', 
                       choices=['highway', 'carla', 'sumo'])
    parser.add_argument('--direction', type=str, default='essential',
                       choices=['forward', 'left', 'right', 'accelerate', 'decelerate', 'all', 'essential'],
                       help='Direction(s) to train. "essential" trains forward, left, right (recommended for thesis).')
    parser.add_argument('--total_timesteps', type=int, default=50000,
                       help='Total training timesteps. Default: 50000 (for thesis/demo). Use 200000+ for better performance.')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use for training (cuda, cuda:0, cpu). Note: PPO with MLP policy is usually faster on CPU')
    
    args = parser.parse_args()
    

    if args.direction == 'all':
        directions = ['forward', 'left', 'right', 'accelerate', 'decelerate']
    elif args.direction == 'essential':

        directions = ['forward', 'left', 'right']
    else:
        directions = [args.direction]
    
    for direction in directions:
        train_primitive(
            direction=direction,
            simulator_type=args.simulator,
            total_timesteps=args.total_timesteps,
            device=args.device
        )

if __name__ == '__main__':
    main()

