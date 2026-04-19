"""
main.py — Assignment 3: Biped RL (1 m Platform Jump with SAC)

Usage examples
--------------
# View the environment (biped + stair in GUI, no model needed):
    python main.py --mode view

# Train SAC (timesteps set in utils.py):
    python main.py --mode train

# Train SAC for a custom number of steps:
    python main.py --mode train --timesteps 500000

# Evaluate the best saved checkpoint (10 episodes, headless):
    python main.py --mode test

# Evaluate with GUI rendering:
    python main.py --mode test --render --episodes 5

# Evaluate a specific model file:
    python main.py --mode test --model_path "models/sac_best/best_model"
"""

import argparse
import os
import time

import numpy as np
import pybullet as p
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from utils import (
    BipedJumpEnv, RewardPlotCallback,
    TOTAL_TIMESTEPS, EVAL_FREQ,
    SAC_CONFIG,
    EVAL_EPISODES, ROBOT_MASS_KG,
)

# ── Algorithm registry ────────────────────────────────────────────────────────
ALGO_MAP = {
    "sac": (SAC, SAC_CONFIG),
}


# ── Environment Preview ────────────────────────────────────────────────────────
def view():
    """Spawns the biped + stair in GUI mode. Press Ctrl+C to quit."""
    import pybullet_data

    cid = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8, physicsClientId=cid)

    p.loadURDF("plane.urdf", physicsClientId=cid)

    assest = os.path.join(os.path.dirname(__file__), "assest")
    p.loadURDF(os.path.join(assest, "biped_.urdf"), [0, 0, 0.81],
               useFixedBase=False, physicsClientId=cid)
    p.loadURDF(os.path.join(assest, "stair.urdf"),  [0, 2, 0],
               p.getQuaternionFromEuler([0, 0, -3.1416]),
               useFixedBase=True, physicsClientId=cid)

    print("[view] Biped + stair spawned. Press Ctrl+C to quit.")
    try:
        while True:
            p.stepSimulation(physicsClientId=cid)
            time.sleep(1 / 240)
    except KeyboardInterrupt:
        pass
    p.disconnect(cid)


# ── Training ──────────────────────────────────────────────────────────────────
def train(timesteps: int, render: bool = False):
    """
    Trains a SAC agent on the 1 m platform jump task and saves the model.
    """
    # ── Output directories ────────────────────────────────────────────────────
    os.makedirs("models/sac_best", exist_ok=True)
    os.makedirs("logs/sac_goal",   exist_ok=True)
    os.makedirs("logs/sac_eval",   exist_ok=True)

    # ── Environments ─────────────────────────────────────────────────────────
    train_env = Monitor(
        BipedJumpEnv(render=render),
        filename="logs/sac_monitor.csv",
        allow_early_resets=True,
    )
    eval_env = Monitor(BipedJumpEnv(render=False))

    # ── Model ─────────────────────────────────────────────────────────────────
    AlgoCls, config = ALGO_MAP["sac"]
    model = AlgoCls(
        env=train_env,
        tensorboard_log="logs/sac_goal/",
        **config
    )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    reward_cb = RewardPlotCallback()

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="models/sac_best/",
        log_path="logs/sac_eval/",
        eval_freq=EVAL_FREQ,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"[train] Starting SAC for {timesteps:,} timesteps …")
    try:
        model.learn(
            total_timesteps=timesteps,
            callback=[reward_cb, eval_cb],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[train] Interrupted — saving crash checkpoint …")
        model.save("models/sac_biped_crashsave.zip")
        print("[train] Crash save: models/sac_biped_crashsave.zip")

    # ── Save final model and reward curve ─────────────────────────────────────
    model.save("models/sac_biped_goal.zip")
    print("[train] Final model saved: models/sac_biped_goal.zip")

    reward_cb.plot_rewards("reward_curve_sac.png")

    train_env.close()
    eval_env.close()


# ── Evaluation ────────────────────────────────────────────────────────────────
def test(model_path: str, episodes: int, render: bool):
    """
    Loads a trained SAC model and evaluates it for a given number of episodes.

    Metrics reported per episode
    ----------------------------
    - Steps taken
    - Total reward
    - Energy consumed  (sum of |torque × velocity| × dt)
    - Distance travelled (Euclidean, spawn → landing)

    Summary metrics printed at the end
    -----------------------------------
    - Average reward
    - Fall rate  (%)
    - Average distance (m)
    - Average energy (J)
    - Cost of Transport (CoT) = Energy / (mass × g × distance)
    """
    DT = 1.0 / 50.0

    # ── Environment & model ───────────────────────────────────────────────────
    env   = BipedJumpEnv(render=render)
    model = SAC.load(model_path, env=env)

    joint_indices = env.get_joint_indices()

    total_energy   = 0.0
    total_distance = 0.0
    total_reward   = 0.0
    fall_count     = 0

    print(f"\n[test] Evaluating {episodes} episodes — model: {model_path}\n")
    print(f"{'Ep':>4}  {'Steps':>6}  {'Reward':>10}  {'Energy(J)':>10}  {'Dist(m)':>8}  {'Result':>8}")
    print("─" * 60)

    for ep in range(episodes):
        obs, _ = env.reset()
        initial_pos = env.robot_initial_position()

        ep_reward   = 0.0
        ep_energy   = 0.0
        ep_steps    = 0
        terminated  = False
        truncated   = False
        fell        = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += reward
            ep_steps  += 1

            # Energy: sum |torque × velocity| × dt
            for idx in joint_indices:
                js = p.getJointState(env.robot_id, idx,
                                     physicsClientId=env.physics_client)
                torque = js[3]
                vel    = js[1]
                ep_energy += abs(torque * vel) * DT

            if info.get("fell", False) or info.get("extreme_tilt", False):
                fell = True

        # Distance from spawn to final position
        final_pos    = env.robot_current_position()
        ep_distance  = float(np.linalg.norm(final_pos - initial_pos))

        total_reward   += ep_reward
        total_energy   += ep_energy
        total_distance += ep_distance
        if fell:
            fall_count += 1

        result = "FELL" if fell else ("OK" if info.get("has_landed") else "NO-LAND")
        print(f"{ep+1:>4}  {ep_steps:>6}  {ep_reward:>10.2f}  "
              f"{ep_energy:>10.4f}  {ep_distance:>8.3f}  {result:>8}")

    # ── Summary ───────────────────────────────────────────────────────────────
    n            = episodes
    avg_reward   = total_reward   / n
    fall_rate    = 100.0 * fall_count / n
    avg_distance = total_distance / n
    avg_energy   = total_energy   / n
    cot          = total_energy   / (ROBOT_MASS_KG * 9.81 * total_distance + 1e-8)

    print("\n" + "═" * 60)
    print("EVALUATION SUMMARY")
    print("═" * 60)
    print(f"  Episodes evaluated : {n}")
    print(f"  Average Reward     : {avg_reward:.2f}")
    print(f"  Fall Rate          : {fall_rate:.1f} %")
    print(f"  Avg Distance (m)   : {avg_distance:.3f}")
    print(f"  Avg Energy (J)     : {avg_energy:.4f}")
    print(f"  Cost of Transport  : {cot:.4f}")
    print("═" * 60)

    env.close()


# ── CLI entry-point ───────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Assignment 3 — Biped 1 m Platform Jump (SAC)"
    )
    parser.add_argument("--mode",       choices=["view", "train", "test"], required=True,
                        help="view: preview env  |  train: train SAC  |  test: evaluate")
    parser.add_argument("--timesteps",  type=int, default=None,
                        help="Override TOTAL_TIMESTEPS from utils.py")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a saved model (.zip) for --mode test")
    parser.add_argument("--episodes",   type=int, default=EVAL_EPISODES,
                        help=f"Evaluation episodes (default: {EVAL_EPISODES})")
    parser.add_argument("--render",     action="store_true",
                        help="Enable PyBullet GUI")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "view":
        view()

    elif args.mode == "train":
        ts = args.timesteps if args.timesteps else TOTAL_TIMESTEPS
        train(ts, args.render)

    elif args.mode == "test":
        model_path = args.model_path if args.model_path else "models/sac_best/best_model"
        test(model_path, args.episodes, args.render)


if __name__ == "__main__":
    main()
