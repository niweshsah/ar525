import time
import numpy as np
import pybullet as p
from utils import BipedJumpEnv

def debug_reward_signals():
    # Initialize env in GUI mode to see the "mock" states
    env = BipedJumpEnv(render=True)
    env.reset()
    
    print("\n--- Starting Reward Sanity Check ---")
    
    # Define "Mock" Scenarios to test Phase-specific rewards
    scenarios = [
        {
            "name": "Phase 0: Standard Walking",
            "pos": [0, 0.2, 1.81],  # On platform, moving forward
            "vel": [0, 1.0, 0],     # vy = 1.0
            "expected_phase": "On Platform"
        },
        {
            "name": "Phase 0: Deep Crouch",
            "pos": [0, 0.4, 1.55],  # Lowered COM
            "vel": [0, 0.5, 0],
            "expected_phase": "On Platform (Crouching)"
        },
        {
            "name": "Phase 1: The Launch (Jump Burst)",
            "pos": [0, 0.6, 1.2],   # Just off the edge
            "vel": [0, 2.0, 1.5],   # High vy and vz
            "expected_phase": "Launch/Edge"
        },
        # {
        #     "name": "Phase 2: Stable Landing",
        #     "pos": [0, 1.5, 0.81],  # On ground plane
        #     "vel": [0, 0, 0],
        #     "orn": p.getQuaternionFromEuler([0, 0, 0]),
        #     "expected_phase": "Landed"
        # }
        
        {
            "name": "Phase 2: Stable Landing",
            "pos": [0, 1.5, 0.90],  # Drop from slightly above ground
            "vel": [0, 0, -2.0],    # Moving downwards into the floor
            "expected_phase": "Landed"
        }
    ]

    for sc in scenarios:
        print(f"\nTesting {sc['name']}...")
        
        pos = sc.get("pos", [0, 0, 1.81])
        vel = sc.get("vel", [0, 0, 0])
        orn = sc.get("orn", p.getQuaternionFromEuler([0, 0, 0]))
        
        p.resetBasePositionAndOrientation(env.robot_id, pos, orn, physicsClientId=env.physics_client)
        p.resetBaseVelocity(env.robot_id, vel, [0, 0, 0], physicsClientId=env.physics_client)
        
        # Step until physics register the contact (max 10 steps)
        final_reward = 0
        final_info = {}
        for step_idx in range(50):
            obs, reward, terminated, truncated, info = env.step(np.zeros(env.n_actuated))
            final_reward = reward
            final_info = info
            
            # If the +100 triggers, or contacts are made, break and print
            if info['has_landed'] or reward > 50.0:
                 print(f"  -> Contact registered on step {step_idx + 1}!")
                 break
        
        print(f"  -> Final Z-Height: {final_info.get('z', 0):.2f}m")
        print(f"  -> Reward Received: {final_reward:.4f}")
        print(f"  -> Info Dict: {final_info}")
        
        time.sleep(1.0)

    env.close()

if __name__ == "__main__":
    debug_reward_signals()