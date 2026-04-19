import time
import numpy as np
import pybullet as p
from utils import BipedJumpEnv

def run_reward_diagnostics():
    print("\n" + "="*60)
    print("🚀 INITIATING SAC REWARD DIAGNOSTICS")
    print("="*60)
    
    # Initialize in GUI mode to visually verify the states
    env = BipedJumpEnv(render=True)
    env.reset()
    
    # Define the exact test cases based on utils.py logic
    scenarios = [
        {
            "name": "TEST 1: Phase 0 - Ideal Walking",
            "desc": "Robot is high on the platform (Z > 1.25), moving forward efficiently.",
            "pos": [0.0, 0.2, 1.81],  # X=0 (centered), Z=1.81 (spawn height)
            "vel": [0.0, 1.5, 0.0],   # Good forward velocity (vy = +1.5)
            "orn": p.getQuaternionFromEuler([0, 0, 0]),
            "expected_reward_range": (2.0, 4.0),
            "max_steps": 1
        },
        {
            "name": "TEST 2: Phase 0 - The Deep Crouch",
            "desc": "Robot lowers its COM to store elastic energy for the jump.",
            "pos": [0.0, 0.4, 1.55],  # Lowered Z-height
            "vel": [0.0, 0.5, 0.0],   # Slowed down
            "orn": p.getQuaternionFromEuler([0, 0, 0]),
            "expected_reward_range": (1.0, 3.0),
            "max_steps": 1
        },
        {
            "name": "TEST 3: Phase 1 - Explosive Launch Impulse",
            "desc": "Robot crosses the edge (Z < 1.25) with positive upward & forward velocity.",
            "pos": [0.0, 0.6, 1.20],  # LOWERED from 1.23 to 1.20 to guarantee Z <= 1.25 after stepping
            "vel": [0.0, 2.5, 1.5],
            "orn": p.getQuaternionFromEuler([0, 0, 0]),
            "expected_reward_range": (50.0, 70.0), 
            "max_steps": 1
        },
        {
            "name": "TEST 4: Phase 2 - In Flight (Bad Behavior)",
            "desc": "Robot is falling but drifting BACKWARDS (-vy). Should be heavily penalized.",
            "pos": [0.0, 1.0, 0.80],   # LOWERED from 1.0 to 0.80 to guarantee Z <= 0.85 (LAND_Z)
            "vel": [0.0, -1.0, -1.0],  
            "orn": p.getQuaternionFromEuler([0, 0, 0]),
            "expected_reward_range": (-5.0, -1.0),
            "max_steps": 1
        },
        {
            "name": "TEST 5: Phase 3 - The Perfect Landing",
            "desc": "Robot drops to the floor and plants both feet. Tests the +100 bonus.",
            "pos": [0.0, 2.0, 0.90],  # Slightly above ground
            "vel": [0.0, 0.5, -2.0],  # Falling downwards
            "orn": p.getQuaternionFromEuler([0, 0, 0]),
            "expected_reward_range": (90.0, 105.0), # The +100 bonus minus minor tilt penalties
            "max_steps": 20 # Need multiple steps for physics engine to register the impact
        },
        {
            "name": "TEST 6: Catastrophe - Faceplant",
            "desc": "Robot torso hits the floor. Tests the -50 termination penalty.",
            "pos": [0.0, 2.5, 0.50],  # Dropped way too low, torso will definitely hit
            "vel": [0.0, 0.0, -3.0],  # Smashing into the ground
            "orn": p.getQuaternionFromEuler([0, 1.5, 0]), # Pitched 90 degrees forward
            "expected_reward_range": (-60.0, -40.0),
            "max_steps": 10
        }
    ]

    for sc in scenarios:
        print(f"\n{sc['name']}")
        print(f"Goal: {sc['desc']}")
        
        # Manually inject the robot state
        p.resetBasePositionAndOrientation(env.robot_id, sc["pos"], sc["orn"], physicsClientId=env.physics_client)
        p.resetBaseVelocity(env.robot_id, sc["vel"], [0, 0, 0], physicsClientId=env.physics_client)
        
        final_reward = 0
        final_info = {}
        zero_action = np.zeros(env.n_actuated)
        
        # Step the simulation
        for step_idx in range(sc["max_steps"]):
            obs, reward, terminated, truncated, info = env.step(zero_action)
            final_reward = reward
            final_info = info
            
            # Break early if a massive reward/penalty is triggered (Landing or Crash)
            if reward > 50.0 or reward < -40.0:
                 print(f"  -> Critical impact registered on step {step_idx + 1}!")
                 break
                 
            # Small delay for GUI visibility
            time.sleep(0.05)
        
        # Output Results
        print(f"  -> Final Z-Height : {final_info.get('z', 0):.3f} m")
        print(f"  -> Landed Flag    : {final_info.get('has_landed', False)}")
        print(f"  -> Reward Received: {final_reward:.4f}")
        
        # Validate against expectations
        min_exp, max_exp = sc["expected_reward_range"]
        if min_exp <= final_reward <= max_exp:
            print("  -> Status         : ✅ PASS")
        else:
            print(f"  -> Status         : ❌ FAIL (Expected between {min_exp} and {max_exp})")
            
        time.sleep(1.0) # Pause before next test

    env.close()
    print("\n" + "="*60)
    print("🏁 DIAGNOSTICS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    run_reward_diagnostics()