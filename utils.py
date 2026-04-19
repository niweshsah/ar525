"""
utils.py — Shared utilities for Assignment 3: Biped 1 m Platform Jump.

Contains
--------
  - SAC_CONFIG          Hyperparameters for Soft Actor-Critic
  - Training constants  TOTAL_TIMESTEPS, EVAL_FREQ, EVAL_EPISODES, ROBOT_MASS_KG
  - RewardPlotCallback  Records episode rewards and saves a plot after training
  - BipedJumpEnv        Gymnasium environment
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time


# ===========================================================================
# Hyperparameters
# ===========================================================================

TOTAL_TIMESTEPS   = 2_000_000
EVAL_FREQ         = 10_000
MAX_EPISODE_STEPS = 500        # must match BipedJumpEnv.max_steps

# ---------------------------------------------------------------------------
# SAC  (Soft Actor-Critic) configuration
# ---------------------------------------------------------------------------
SAC_CONFIG = dict(
    policy        = "MlpPolicy",
    learning_rate = 3e-4,
    buffer_size   = 1_000_000,
    batch_size    = 256,
    tau           = 0.005,
    gamma         = 0.99,
    ent_coef      = "auto",
    verbose       = 1,
)

# ---------------------------------------------------------------------------
# Evaluation / metric settings
# ---------------------------------------------------------------------------
EVAL_EPISODES = 10
ROBOT_MASS_KG = 2.05   # used to compute Cost of Transport (CoT)


# ===========================================================================
# RewardPlotCallback
# ===========================================================================

class RewardPlotCallback(BaseCallback):
    """Records episode rewards during training and saves a plot at the end."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self._current_episode_reward = 0.0

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0])[0]
        done   = self.locals.get("dones",   [False])[0]
        self._current_episode_reward += reward
        if done:
            self.episode_rewards.append(self._current_episode_reward)
            self._current_episode_reward = 0.0
        return True

    def plot_rewards(self, save_path="reward_curve_sac.png"):
        if not self.episode_rewards:
            print("No episode rewards recorded yet.")
            return
        plt.figure(figsize=(10, 5))
        plt.plot(self.episode_rewards, alpha=0.6, label="Episode Reward")
        window = 20
        if len(self.episode_rewards) >= window:
            rolling = [
                sum(self.episode_rewards[max(0, i - window):i]) / min(i, window)
                for i in range(1, len(self.episode_rewards) + 1)
            ]
            plt.plot(rolling, color="red", linewidth=2, label=f"{window}-ep Rolling Avg")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("SAC Training Reward Curve — Biped 1 m Jump")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Reward plot saved to {save_path}")


# ===========================================================================
# BipedJumpEnv
# ===========================================================================

_ASSEST_DIR = os.path.join(os.path.dirname(__file__), "assest")


class BipedJumpEnv(gym.Env):
    """
    Task  : biped spawns on a 1 m platform, must jump off and land upright.

    Forward axis convention
    -----------------------
    The stair / ground target is placed at [0, 2, 0] in main.py, so the
    robot must move in the +Y direction.  All "forward" velocity terms
    use vy (not vx).

    Jump phases
    -----------
    PHASE 0  On platform   z > ON_PLAT_Z (~1.25 m)
             Walk forward (+Y), crouch to store energy, then leap.
    PHASE 1  Edge / launch ON_PLAT_Z >= z > LAND_Z
             Reward upward+forward velocity burst (the jump impulse).
    PHASE 2  In flight / descending  z <= LAND_Z, not yet landed
             Maintain upright, reward forward motion, penalise tumbling.
    PHASE 3  Landing       foot contact with ground plane
             One-time big bonus + per-step stability reward.
    """

    PLATFORM_H = 1.0
    SPAWN_Z    = 1.0 + 0.81   # platform top + standing COM height
    GROUND_Z   = 0.81         # COM when standing on flat ground

    # Phase thresholds
    ON_PLAT_Z  = PLATFORM_H + 0.25   # 1.25 m — above this = on platform
    LAND_Z     = PLATFORM_H * 0.85   # 0.85 m — below this = landing zone

    def __init__(self, render=False):
        super().__init__()
        self.render_mode = render
        cid = p.connect(p.GUI if render else p.DIRECT)
        self.physics_client = cid

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8, physicsClientId=cid)
        self.timestep = 1.0 / 50.0
        p.setTimeStep(self.timestep, physicsClientId=cid)

        self.max_steps         = 500
        self.step_counter      = 0
        self.land_stable_steps = 0
        # In BipedJumpEnv.__init__
        
        
        self._landing_rewarded = False

        

        # Ground plane
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)
        p.changeDynamics(self.plane_id, -1, lateralFriction=1.0, physicsClientId=cid)

        # 1 m platform (box 1.2 x 1.2 x 1.0 m, centre z = 0.5)
        plat_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.6, 0.6, 0.5],
                                          physicsClientId=cid)
        plat_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.6, 0.6, 0.5],
                                       rgbaColor=[0.55, 0.27, 0.07, 1],
                                       physicsClientId=cid)
        self.platform_id = p.createMultiBody(0, plat_col, plat_vis,
                                              [0, 0, 0.5], physicsClientId=cid)

        # Robot
        urdf_path = os.path.join(_ASSEST_DIR, "biped_.urdf")
        self.robot_id = p.loadURDF(urdf_path, [0, 0, self.SPAWN_Z],
                                    useFixedBase=False, physicsClientId=cid)
        p.changeDynamics(self.robot_id, -1,
                         linearDamping=0.5, angularDamping=0.5,
                         physicsClientId=cid)

        # Joint discovery
        self.joint_indices   = []
        self.joint_limits    = []
        self.left_foot_link  = 2
        self.right_foot_link = 5

        for i in range(p.getNumJoints(self.robot_id, physicsClientId=cid)):
            ji = p.getJointInfo(self.robot_id, i, physicsClientId=cid)
            if ji[2] == p.JOINT_REVOLUTE:
                self.joint_indices.append(i)
                self.joint_limits.append((ji[8], ji[9]))
            if b"left_foot"  in ji[12]: self.left_foot_link  = i
            if b"right_foot" in ji[12]: self.right_foot_link = i

        p.changeDynamics(self.robot_id, self.left_foot_link,
                         lateralFriction=2.0, physicsClientId=cid)
        p.changeDynamics(self.robot_id, self.right_foot_link,
                         lateralFriction=2.0, physicsClientId=cid)

        self.n_actuated = len(self.joint_indices)

        # Spaces
        self.action_space = spaces.Box(-1.0, 1.0,
                                       shape=(self.n_actuated,), dtype=np.float32)
        obs_dim  = self.n_actuated * 2 + 3 + 3 + 3 + 2 + 1 + 1
        obs_high = np.full(obs_dim, np.finfo(np.float32).max, dtype=np.float32)
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float32)

        # Internal state
        self.prev_z         = self.SPAWN_Z
        self.has_landed     = False
        self._initial_pos   = None
        self._min_z_on_plat = self.SPAWN_Z   # tracks deepest crouch on platform
        self._jump_rewarded = False           # one-time jump impulse bonus flag

        self.reset()

    # ------------------------------------------------------------------
    # def reset(self, seed=None, options=None):
    #     cid = self.physics_client
    #     p.resetBasePositionAndOrientation(
    #         self.robot_id, [0, 0, self.SPAWN_Z],
    #         p.getQuaternionFromEuler([0, 0, 0]),
    #         physicsClientId=cid)
    #     p.resetBaseVelocity(self.robot_id, [0, 0, 0], [0, 0, 0],
    #                         physicsClientId=cid)
    #     for idx in self.joint_indices:
    #         p.resetJointState(self.robot_id, idx, 0.0, 0.0, physicsClientId=cid)

    #     self.step_counter      = 0
    #     self.land_stable_steps = 0
    #     self.has_landed        = False
    #     self.prev_z            = self.SPAWN_Z
    #     self._min_z_on_plat    = self.SPAWN_Z
    #     self._jump_rewarded    = False
    #     self._initial_pos      = np.array([0.0, 0.0, self.SPAWN_Z])
    #     # In BipedJumpEnv.reset
    #     self._landing_rewarded = False

    #     for _ in range(5):
    #         p.stepSimulation(physicsClientId=cid)

    #     return self._get_obs(), {}
    
    
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None): # This one spawns the robot at the ledge instead of the center of the platform, for curriculum learning and testing purposes.
        cid = self.physics_client
        
        # --- CURRICULUM OVERRIDE: Spawn at the ledge ---
        SPAWN_Y = 0.5  # Platform ledge is at y = 0.6
        
        p.resetBasePositionAndOrientation(
            self.robot_id, [0, SPAWN_Y, self.SPAWN_Z],
            p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=cid)
            
        p.resetBaseVelocity(self.robot_id, [0, 0, 0], [0, 0, 0],
                            physicsClientId=cid)
                            
        for idx in self.joint_indices:
            p.resetJointState(self.robot_id, idx, 0.0, 0.0, physicsClientId=cid)

        self.step_counter      = 0
        self.land_stable_steps = 0
        self.has_landed        = False
        self.prev_z            = self.SPAWN_Z
        self._min_z_on_plat    = self.SPAWN_Z
        self._jump_rewarded    = False
        
        # --- CURRICULUM OVERRIDE: Update initial pos for accurate CoT math ---
        self._initial_pos      = np.array([0.0, SPAWN_Y, self.SPAWN_Z])
        
        self._landing_rewarded = False

        for _ in range(5):
            p.stepSimulation(physicsClientId=cid)

        return self._get_obs(), {}

    # ------------------------------------------------------------------
    def _safe_contacts(self, link_id):
        """getContactPoints returns None on some PyBullet builds — guard it."""
        pts = p.getContactPoints(
            self.robot_id, self.plane_id,
            linkIndexA=link_id,
            physicsClientId=self.physics_client)
        return len(pts) if pts is not None else 0

    def _foot_contacts(self):
        """Return (left_contact, right_contact) as booleans."""
        return (
            self._safe_contacts(self.left_foot_link)  > 0,
            self._safe_contacts(self.right_foot_link) > 0,
        )

    def _torso_contact(self):
        """True if robot base/torso touches the ground plane."""
        return self._safe_contacts(-1) > 0

    # ------------------------------------------------------------------
    def _get_obs(self):
        cid = self.physics_client
        n   = self.n_actuated

        joint_pos = np.zeros(n, dtype=np.float32)
        joint_vel = np.zeros(n, dtype=np.float32)
        for k, idx in enumerate(self.joint_indices):
            js = p.getJointState(self.robot_id, idx, physicsClientId=cid)
            lo, hi = self.joint_limits[k]
            rng = (hi - lo) if (hi - lo) > 1e-6 else 1.0
            joint_pos[k] = np.clip(2.0 * (js[0] - lo) / rng - 1.0, -1.0, 1.0)
            joint_vel[k] = np.clip(js[1] / 10.0, -1.0, 1.0)

        pos, orn_q = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=cid)
        lin_vel, _ = p.getBaseVelocity(self.robot_id, physicsClientId=cid)
        roll, pitch, yaw = p.getEulerFromQuaternion(orn_q)

        pos     = np.array(pos,     dtype=np.float32)
        lin_vel = np.array(lin_vel, dtype=np.float32)
        euler   = np.array([roll, pitch, yaw], dtype=np.float32)

        c_left, c_right = self._foot_contacts()
        phase      = float(pos[2] < (self.PLATFORM_H + 0.5))
        has_landed = float(self.has_landed)

        return np.concatenate([
            joint_pos, joint_vel,
            pos, lin_vel, euler,
            [float(c_left), float(c_right)],
            [phase], [has_landed]
        ]).astype(np.float32)

    # ------------------------------------------------------------------
    def _energy_penalty(self):
        """Return −0.005 * sum(|torque * velocity|) * dt."""
        cost = 0.0
        for idx in self.joint_indices:
            js = p.getJointState(self.robot_id, idx,
                                 physicsClientId=self.physics_client)
            cost += abs(js[3] * js[1])
        return -0.005 * cost * self.timestep

    # ------------------------------------------------------------------
    # def _compute_reward(self, pos, orn_q, lin_vel, landed_now):
    #     """
    #     Phase-aware reward function.

    #     Summary of all reward terms
    #     ───────────────────────────
    #     PHASE 0  (on platform, z > 1.25)
    #       r_forward  +2.0 * clip(vy, -1, 3)       move in +Y direction
    #       r_lateral  -1.5 * x^2                   stay centred (x=0)
    #       r_crouch   +3.0 * clip(SPAWN_Z - z, 0, 0.3)  reward lowering COM
    #       r_upright  -2.0 * (|roll|+|pitch|)      stay upright while walking
    #       r_energy   -0.005 * sum|tau*omega|*dt   energy efficiency
    #       r_survive  +0.1                         alive bonus

    #     PHASE 1  (edge/launch, 0.85 < z <= 1.25)
    #       r_jump     +30*(1+crouch_quality)       one-time jump impulse bonus
    #       r_launch   +2*clip(vy,0,3)+1.5*clip(vz,0,2)  reward the leap
    #       r_fall     +2*clip(prev_z - z, 0, 0.4) downward progress if past peak
    #       r_upright  (same)
    #       r_energy   (same)

    #     PHASE 2  (below platform, not yet landed, z <= 0.85)
    #       r_fwd      +1.0 * clip(vy, 0, 3)        keep going forward
    #       r_no_back  -3.0 * max(0, -vy)           heavy penalty for drifting back
    #       r_upright  (same)
    #       r_energy   (same)

    #     PHASE 3  (landed)
    #       r_land     +100 * upright_quality        one-time landing bonus
    #       r_stable   +1.0 per step (both feet)    stability bonus
    #       r_drift    -1.0*(|vx|+|vy|)             no sliding post-landing
    #       r_torso    -50                           torso hits ground = catastrophe
    #     """
    #     roll, pitch, yaw = p.getEulerFromQuaternion(orn_q)
    #     x, y, z          = pos
    #     vx, vy, vz       = lin_vel

    #     c_left, c_right  = self._foot_contacts()
    #     r_energy         = self._energy_penalty()

    #     # Upright penalty — capped to avoid dominating early training
    #     r_upright = -2.0 * min(abs(roll) + abs(pitch), 1.5)

    #     reward = 0.0

    #     # ── PHASE 0: On platform ──────────────────────────────────────
    #     if z > self.ON_PLAT_Z:
    #         self._min_z_on_plat = min(self._min_z_on_plat, z)

    #         # Forward locomotion in +Y direction
    #         r_forward = 2.0 * np.clip(vy, -1.0, 3.0)

    #         # Lateral alignment (stay at x ~ 0)
    #         r_lateral = -1.5 * x ** 2

    #         # Crouch reward: lower COM = stored elastic energy for jump
    #         crouch_depth = self.SPAWN_Z - z                        # > 0 when crouching
    #         r_crouch     = 3.0 * np.clip(crouch_depth, 0.0, 0.3)

    #         r_survive = 0.1

    #         reward = r_forward + r_lateral + r_crouch + r_upright + r_energy + r_survive

    #     # ── PHASE 1: Edge / launch zone ──────────────────────────────
    #     elif z > self.LAND_Z:

    #         # One-time jump impulse bonus — fires when robot launches
    #         if (not self._jump_rewarded) and (vz > 0.3) and (vy > 0.2):
    #             crouch_quality = np.clip(
    #                 (self.SPAWN_Z - self._min_z_on_plat) / 0.3, 0.0, 1.0
    #             )
    #             reward += 30.0 * (1.0 + crouch_quality)
    #             self._jump_rewarded = True

    #         # Reward the upward+forward velocity burst during leap
    #         r_launch = 2.0 * np.clip(vy, 0.0, 3.0) + 1.5 * np.clip(vz, 0.0, 2.0)

    #         # Also reward downward progress if already past peak of arc
    #         z_progress = self.prev_z - z
    #         r_fall     = 2.0 * np.clip(z_progress, 0.0, 0.4)

    #         reward += r_launch + r_fall + r_upright + r_energy

    #     # ── PHASE 2 / 3: Below platform ──────────────────────────────
    #     else:
    #         both_feet = c_left and c_right

    #         # One-time landing bonus
    #         if landed_now and both_feet:
    #             upright_quality = max(0.0, 1.0 - (abs(roll) + abs(pitch)) / 0.5)
    #             reward += 100.0 * upright_quality

    #         if self.has_landed:
    #             # Per-step stability reward once on ground
    #             if both_feet:
    #                 r_stable = 1.0
    #                 r_drift  = -1.0 * (abs(vx) + abs(vy))
    #                 reward  += r_stable + r_drift + r_upright + r_energy
    #             else:
    #                 # Lost footing after landing
    #                 reward += -5.0 + r_upright + r_energy
    #         else:
    #             # Still in free-fall — keep going forward, penalise going back
    #             r_fwd_flight = 1.0 * np.clip(vy, 0.0, 3.0)
    #             r_no_back    = -3.0 * max(0.0, -vy)
    #             reward      += r_fwd_flight + r_no_back + r_upright + r_energy

    #         # Catastrophic: torso hits ground
    #         if self._torso_contact():
    #             reward += -50.0

    #     self.prev_z = z
    #     return float(reward)

    # ------------------------------------------------------------------
    def get_joint_indices(self):
        return self.joint_indices

    def robot_initial_position(self):
        return self._initial_pos.copy()

    def robot_current_position(self):
        pos, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.physics_client)
        return np.array(pos, dtype=np.float32)

    # ------------------------------------------------------------------
    # def step(self, action):
    #     cid = self.physics_client

    #     # Scale action in [-1,1] to joint position targets
    #     for k, idx in enumerate(self.joint_indices):
    #         lo, hi     = self.joint_limits[k]
    #         target_pos = lo + (action[k] + 1.0) * 0.5 * (hi - lo)
    #         p.setJointMotorControl2(
    #             self.robot_id, idx,
    #             p.POSITION_CONTROL,
    #             targetPosition=target_pos,
    #             force=50.0,
    #             physicsClientId=cid)

    #     p.stepSimulation(physicsClientId=cid)
    #     self.step_counter += 1

    #     if self.render_mode:
    #         time.sleep(self.timestep)

    #     pos, orn_q = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=cid)
    #     lin_vel, _ = p.getBaseVelocity(self.robot_id, physicsClientId=cid)
    #     roll, pitch, yaw = p.getEulerFromQuaternion(orn_q)
    #     x, y, z = pos

    #     c_left, c_right = self._foot_contacts()

    #     # Landing detection
    #     landed_now = False
    #     if (not self.has_landed) and (z < self.LAND_Z) and (c_left or c_right):
    #         self.has_landed = True
    #         landed_now      = True

    #     if self.has_landed and (c_left or c_right):
    #         self.land_stable_steps += 1

    #     reward = self._compute_reward(pos, orn_q, lin_vel, landed_now)

    #     # Termination conditions
    #     fell         = self._torso_contact()
    #     extreme_tilt = (abs(roll) > 1.05 or abs(pitch) > 1.05)   # ~60 deg
    #     stable_landing = (
    #         self.has_landed
    #         and self.land_stable_steps >= 20
    #         and (c_left and c_right)
    #         and abs(roll) < 0.3 and abs(pitch) < 0.3
    #     )

    #     terminated = fell or extreme_tilt or stable_landing
    #     truncated  = self.step_counter >= self.max_steps

    #     obs  = self._get_obs()
    #     info = {
    #         "fell":           fell,
    #         "extreme_tilt":   extreme_tilt,
    #         "stable_landing": stable_landing,
    #         "has_landed":     self.has_landed,
    #         "z":              z,
    #     }
    #     return obs, reward, terminated, truncated, info
    
    
    
    
    def step(self, action):
        cid = self.physics_client

        # Scale action in [-1,1] to joint position targets
        for k, idx in enumerate(self.joint_indices):
            lo, hi     = self.joint_limits[k]
            target_pos = lo + (action[k] + 1.0) * 0.5 * (hi - lo)
            p.setJointMotorControl2(
                self.robot_id, idx,
                p.POSITION_CONTROL,
                targetPosition=target_pos,
                force=50.0,
                physicsClientId=cid)

        p.stepSimulation(physicsClientId=cid)
        self.step_counter += 1

        if self.render_mode:
            time.sleep(self.timestep)

        pos, orn_q = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=cid)
        lin_vel, _ = p.getBaseVelocity(self.robot_id, physicsClientId=cid)
        roll, pitch, yaw = p.getEulerFromQuaternion(orn_q)
        x, y, z = pos

        c_left, c_right = self._foot_contacts()

        # Landing detection (Fixed: Removed landed_now race condition)
        if (not self.has_landed) and (z < self.LAND_Z) and (c_left or c_right):
            self.has_landed = True

        if self.has_landed and (c_left or c_right):
            self.land_stable_steps += 1

        # Calculate reward without passing landed_now
        reward = self._compute_reward(pos, orn_q, lin_vel)

        # Termination conditions
        fell         = self._torso_contact()
        extreme_tilt = (abs(roll) > 1.05 or abs(pitch) > 1.05)   # ~60 deg
        stable_landing = (
            self.has_landed
            and self.land_stable_steps >= 20
            and (c_left and c_right)
            and abs(roll) < 0.3 and abs(pitch) < 0.3
        )

        terminated = fell or extreme_tilt or stable_landing
        truncated  = self.step_counter >= self.max_steps

        obs  = self._get_obs()
        info = {
            "fell":           fell,
            "extreme_tilt":   extreme_tilt,
            "stable_landing": stable_landing,
            "has_landed":     self.has_landed,
            "z":              z,
        }
        return obs, reward, terminated, truncated, info


    def _compute_reward(self, pos, orn_q, lin_vel):
        """
        Phase-aware reward function.

        Summary of all reward terms
        ───────────────────────────
        PHASE 0  (on platform, z > 1.25)
          r_forward  +2.0 * clip(vy, -1, 3)       move in +Y direction
          r_lateral  -1.5 * x^2                   stay centred (x=0)
          r_crouch   +3.0 * clip(SPAWN_Z - z, 0, 0.3)  reward lowering COM
          r_upright  -2.0 * (|roll|+|pitch|)      stay upright while walking
          r_energy   -0.005 * sum|tau*omega|*dt   energy efficiency
          r_survive  +0.1                         alive bonus

        PHASE 1  (edge/launch, 0.85 < z <= 1.25)
          r_jump     +30*(1+crouch_quality)       one-time jump impulse bonus
          r_launch   +2*clip(vy,0,3)+1.5*clip(vz,0,2)  reward the leap
          r_fall     +2*clip(prev_z - z, 0, 0.4) downward progress if past peak
          r_upright  (same)
          r_energy   (same)

        PHASE 2  (below platform, not yet landed, z <= 0.85)
          r_fwd      +1.0 * clip(vy, 0, 3)        keep going forward
          r_no_back  -3.0 * max(0, -vy)           heavy penalty for drifting back
          r_upright  (same)
          r_energy   (same)

        PHASE 3  (landed)
          r_land     +100 * upright_quality        one-time landing bonus
          r_stable   +1.0 per step (both feet)    stability bonus
          r_drift    -1.0*(|vx|+|vy|)             no sliding post-landing
          r_torso    -50                           torso hits ground = catastrophe
        """
        roll, pitch, yaw = p.getEulerFromQuaternion(orn_q)
        x, y, z          = pos
        vx, vy, vz       = lin_vel

        c_left, c_right  = self._foot_contacts()
        r_energy         = self._energy_penalty()

        # Upright penalty — capped to avoid dominating early training
        r_upright = -2.0 * min(abs(roll) + abs(pitch), 1.5)

        reward = 0.0

        # ── PHASE 0: On platform ──────────────────────────────────────
        if z > self.ON_PLAT_Z:
            self._min_z_on_plat = min(self._min_z_on_plat, z)

            # Forward locomotion in +Y direction
            r_forward = 2.0 * np.clip(vy, -1.0, 3.0)

            # Lateral alignment (stay at x ~ 0)
            r_lateral = -1.5 * x ** 2

            # Crouch reward: lower COM = stored elastic energy for jump
            crouch_depth = self.SPAWN_Z - z                        # > 0 when crouching
            r_crouch     = 3.0 * np.clip(crouch_depth, 0.0, 0.3)

            r_survive = 0.1

            reward = r_forward + r_lateral + r_crouch + r_upright + r_energy + r_survive

        # ── PHASE 1: Edge / launch zone ──────────────────────────────
        elif z > self.LAND_Z:

            # One-time jump impulse bonus — fires when robot launches
            if (not self._jump_rewarded) and (vz > 0.3) and (vy > 0.2):
                crouch_quality = np.clip(
                    (self.SPAWN_Z - self._min_z_on_plat) / 0.3, 0.0, 1.0
                )
                reward += 30.0 * (1.0 + crouch_quality)
                self._jump_rewarded = True

            # Reward the upward+forward velocity burst during leap
            r_launch = 2.0 * np.clip(vy, 0.0, 3.0) + 1.5 * np.clip(vz, 0.0, 2.0)

            # Also reward downward progress if already past peak of arc
            z_progress = self.prev_z - z
            r_fall     = 2.0 * np.clip(z_progress, 0.0, 0.4)

            reward += r_launch + r_fall + r_upright + r_energy

        # ── PHASE 2 / 3: Below platform ──────────────────────────────
        else:
            both_feet = c_left and c_right

            # Fixed: One-time landing bonus triggers the FIRST time both feet are down
            if self.has_landed and both_feet and not getattr(self, '_landing_rewarded', False):
                upright_quality = max(0.0, 1.0 - (abs(roll) + abs(pitch)) / 0.5)
                reward += 100.0 * upright_quality
                self._landing_rewarded = True

            if self.has_landed:
                # Per-step stability reward once on ground
                if both_feet:
                    r_stable = 1.0
                    r_drift  = -1.0 * (abs(vx) + abs(vy))
                    reward  += r_stable + r_drift + r_upright + r_energy
                else:
                    # Lost footing after landing
                    reward += -5.0 + r_upright + r_energy
            else:
                # Still in free-fall — keep going forward, penalise going back
                r_fwd_flight = 1.0 * np.clip(vy, 0.0, 3.0)
                r_no_back    = -3.0 * max(0.0, -vy)
                reward      += r_fwd_flight + r_no_back + r_upright + r_energy

            # Catastrophic: torso hits ground
            if self._torso_contact():
                reward += -50.0

        self.prev_z = z
        return float(reward)

    # ------------------------------------------------------------------
    def close(self):
        p.disconnect(self.physics_client)
