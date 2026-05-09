"""Inspect Highway-Env observations used by the wrapper."""

import numpy as np
try:
    import gymnasium as gym
except ImportError:
    import gym

try:
    import highway_env
except ImportError:
    print("highway-env not installed")
    exit(1)


try:
    env = gym.make('highway-fast-v0')
except:
    try:
        env = gym.make('highway-v0')
    except:
        env = gym.make('highway-v1')


obs, info = env.reset()
print(f"Observation shape: {obs.shape}")
print(f"Observation (first 10): {obs[:10]}")
print(f"Observation type: {type(obs)}")


print(f"\nEnvironment attributes:")
print(f"  - Has 'vehicle': {hasattr(env, 'vehicle')}")
if hasattr(env, 'vehicle'):
    print(f"  - Vehicle type: {type(env.vehicle)}")
    try:
        print(f"  - Vehicle position: {env.vehicle.position}")
    except:
        print(f"  - Cannot access vehicle.position")


if hasattr(env, 'unwrapped'):
    unwrapped = env.unwrapped
    print(f"\nUnwrapped environment:")
    print(f"  - Has 'vehicle': {hasattr(unwrapped, 'vehicle')}")
    if hasattr(unwrapped, 'vehicle'):
        print(f"  - Vehicle type: {type(unwrapped.vehicle)}")
        try:
            print(f"  - Vehicle position: {unwrapped.vehicle.position}")
        except:
            print(f"  - Cannot access vehicle.position")


print(f"\nExecuting steps...")
for i in range(5):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {i+1}: obs shape={obs.shape}, reward={reward:.3f}")
    if hasattr(env, 'vehicle'):
        try:
            pos = env.vehicle.position
            print(f"  Vehicle position: {pos}")
        except:
            pass
    if done or truncated:
        obs, info = env.reset()
        break

env.close()

