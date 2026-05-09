"""Smoke-test the autonomous driving environment wrapper."""

import sys
try:
    import gymnasium as gym
    print("Using gymnasium")
except ImportError:
    import gym
    print("Using gym (consider upgrading to gymnasium)")

from envs import AutonomousDrivingEnv

def test_env():
    print("Testing AutonomousDrivingEnv...")
    

    print("\n1. Testing Highway-Env...")
    try:
        env = AutonomousDrivingEnv(simulator_type='highway', max_steps=100)
        obs, info = env.reset()
        print(f"   ✓ Reset successful, obs shape: {obs.shape}")
        
        action = env.action_space.sample()
        result = env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            print(f"   ✓ Step successful (gymnasium format)")
        else:
            obs, reward, done, info = result
            print(f"   ✓ Step successful (gym format)")
        
        env.close()
        print("   ✓ Highway-Env test passed!")
    except Exception as e:
        print(f"   ✗ Highway-Env test failed: {e}")
        import traceback
        traceback.print_exc()
    

    print("\n2. Testing CARLA...")
    try:
        env = AutonomousDrivingEnv(simulator_type='carla', max_steps=100)
        obs, info = env.reset()
        print(f"   ✓ Reset successful, obs shape: {obs.shape}")
        
        action = env.action_space.sample()
        result = env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            print(f"   ✓ Step successful (gymnasium format)")
        else:
            obs, reward, done, info = result
            print(f"   ✓ Step successful (gym format)")
        
        env.close()
        print("   ✓ CARLA test passed!")
    except Exception as e:
        print(f"   ✗ CARLA test failed: {e}")
        print("   (This is expected if CARLA server is not running)")

if __name__ == '__main__':
    test_env()

