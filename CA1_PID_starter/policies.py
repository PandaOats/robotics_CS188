import numpy as np
from pid import PID
import time

def quat_normalize(q):
    return q / np.linalg.norm(q)

def quat_conj(q):  # xyzw
    return np.array([-q[0], -q[1], -q[2], q[3]])

def quat_inv(q):
    return quat_conj(q) / np.dot(q, q)

def quat_mul(q1, q2):  # xyzw * xyzw
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

def quat_to_rotvec(q):
    q = quat_normalize(q)
    # shortest rotation
    if q[3] < 0:
        q = -q
    v = q[:3]
    w = np.clip(q[3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(0.0001, 1.0 - w*w))
    axis = v / s
    return axis * angle

def rotvec_error(q_cur, q_tgt):
    q_cur = quat_normalize(q_cur)
    q_tgt = quat_normalize(q_tgt)
    if np.dot(q_cur, q_tgt) < 0:
        q_tgt = -q_tgt
    q_err = quat_mul(q_tgt, quat_inv(q_cur))
    return quat_to_rotvec(q_err)

def rotate_vec(q, v):
    q = quat_normalize(q)
    vq = np.array([v[0], v[1], v[2], 0.0])
    return quat_mul(quat_mul(q, vq), quat_inv(q))[:3]



class StackPolicy(object):
    """
    Policy for the Block Stacking task.
    Phase 1: Hover over Cube A.
    Phase 2: Lower and Grasp Cube A.
    Phase 3: Lift and Move above Cube B.
    Phase 4: Stack on Cube B and Release.
    """
    def __init__(self, obs):
        """
        Args:
            obs (dict): Includes 'cubeA_pos' and 'cubeB_pos'.
        """
        # Initialize PID controller and waypoints here
        
        #self.cubeA_pos = obs["cubeA_pos"]
        #self.cubeB_pos = obs["cubeB_pos"]
        self.setTarget = True
        self.initial_eef_pos = obs["robot0_eef_pos"]
        self.controller = PID(kp=1.2, ki=0.25, kd=1.4, target=obs["cubeA_pos"] + np.array([0, 0, 0]))
        
        self.stage = 0  # Track the current phase of the policy
        self.last_grip = obs["robot0_gripper_qpos"][0]  # Track gripper state
        
        
    def get_action(self, obs):
        """
        Returns:
            np.ndarray: 7D action (Delta-X, Delta-Y, Delta-Z, Axis-Angle [3], Gripper).
        """
        eef_pos = obs["robot0_eef_pos"]
        
        cubeA_pos = obs["cubeA_pos"]
        cubeB_pos = obs["cubeB_pos"]

        # Use controller method to update control signal.
        action = np.zeros(7)
        delta_grip = 0
        if self.stage == 0:
            target_pos = cubeA_pos.copy() + np.array([0, 0, 0])
            target_pos[2] = self.initial_eef_pos[2]
            action[6] = -1
        elif self.stage == 1:
            target_pos = eef_pos.copy()
            target_pos[2] = cubeA_pos[2]
        elif self.stage == 2:
            target_pos = cubeA_pos.copy()
            action[6] = 1
        elif self.stage == 3:
            target_pos = cubeA_pos.copy()
            action[6] = 1
            delta_grip = abs(self.last_grip - obs["robot0_gripper_qpos"][0])
            self.last_grip = obs["robot0_gripper_qpos"][0]
        elif self.stage == 4:
            target_pos = cubeB_pos.copy() + np.array([0, 0, 0.2])
        elif self.stage == 5:
            target_pos = cubeB_pos.copy() + np.array([0, 0, 0.1])
        elif self.stage == 6:
            target_pos = self.controller.target.copy()
            action[6] = -1
        elif self.stage == 7:
            target_pos = self.controller.target.copy()
            action[6] = -1
            delta_grip = abs(self.last_grip - obs["robot0_gripper_qpos"][0])
            self.last_grip = obs["robot0_gripper_qpos"][0]
        else:
            target_pos = self.initial_eef_pos.copy()
            
        if self.setTarget:
            self.controller.reset(target=target_pos)
            self.setTarget = False
        
        action_output = self.controller.update(eef_pos, dt=1)
        action[0:3] = action_output
        
        
        if np.linalg.norm(self.controller.target - eef_pos) < 0.01 and delta_grip <= 0.0001:
            if self.stage != 7 or obs["robot0_gripper_qpos"][0] >= 0.03:
                self.stage += 1
                self.setTarget = True
        
        return action

class NutAssemblyPolicy(object):
    def __init__(self, obs):
        self.setTarget = True
        self.initial_eef_pos = obs["robot0_eef_pos"]
        
        self.initial_eef_quat = obs["robot0_eef_quat"]
        self.initial_yaw = self.yaw_from_quat(self.initial_eef_quat)
        self.yaw_setpoint = self.initial_yaw

        
        target_set = np.zeros(7)
        target_set[0:3] = obs["robot0_eef_pos"] + np.array([0, 0, 0])
        target_set[3:6] = [0,0,0]
        target_set[6] = 0  # Placeholder for gripper (not used in PID)
        
        # Tuned for smoother, damped approach on nut assembly
        self.controller = PID(kp=1.6, ki=0.0, kd=1.4, target=target_set)
        
        self.stage = 0  # Track the current phase of the policy
        
        
        # --- placement / grasp bookkeeping ---
        self.nut_to_eef_offset = None

        # --- gripper tuning (more robust + faster) ---
        self.grip_open_thresh = 0.03
        self.grip_close_thresh = 0.003
        self.grip_pos_eps = 5e-5
        self.grip_vel_eps = 5e-4
        self.grip_still_needed = 2
        self.grip_max_steps = 25
        self.grip_steps = 0
        self.grip_start = False
        self.grip_moving = False
        self.isOpen = -1  # Gripper open
        self.last_qpos = obs["robot0_gripper_qpos"][0]
        self.still_count = 0
        
        self.max_dpos = 0.4           # clip translation action to reduce bouncing
        self.pos_hold = 0
        self.pos_hold_needed = 4
        
        self.round_nut_turn = True

    
    # --------------------------------------------------
    # HELPERS ------------------------------------------
    # --------------------------------------------------
    
    def wrap_pi(self, a: float) -> float:
        return (a + np.pi) % (2 * np.pi) - np.pi
    
    def yaw_from_quat(self, quat):
            x, y, z, w = quat
            return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
    def target_quat_from_yaw(self, target_yaw: float):
        dyaw = self.wrap_pi(target_yaw - self.initial_yaw)
        half = 0.5 * dyaw
        q_dyaw = np.array([0.0, 0.0, np.sin(half), np.cos(half)])  # xyzw
        return quat_mul(q_dyaw, self.initial_eef_quat)

        
    def compute_handle_offset(self, nut_pos, nut_quat, eef_pos, handle_offset: float):
        local_handle_dir = np.array([1.0, 0.0, 0.0])   # try +X first (can switch to [-1,0,0] or [0,1,0], etc.)
        off_world = rotate_vec(nut_quat, handle_offset * local_handle_dir)
        return nut_pos + off_world
    

    """def yaw_step_action(self, eef_quat, target_yaw, kp_yaw=2.0, max_drot=0.50):
        cur_yaw = self.yaw_from_quat(eef_quat)
        yaw_err = self.wrap_pi(target_yaw - cur_yaw)
        dRz = np.clip(kp_yaw * yaw_err, -max_drot, max_drot)
        return np.array([0.0, 0.0, dRz])"""
    def yaw_step_action(self, eef_quat, target_yaw, kp_rot=1.2, max_drot=0.20, deadband=0.05):
        cur_yaw = self.yaw_from_quat(eef_quat)
        yaw_err = self.wrap_pi(target_yaw - cur_yaw)

        # 180° symmetry: fold error into [-pi/2, pi/2]
        if yaw_err > np.pi / 2:
            yaw_err -= np.pi
        elif yaw_err < -np.pi / 2:
            yaw_err += np.pi

        if abs(yaw_err) < deadband:
            return np.zeros(3)

        dRz = np.clip(kp_rot * yaw_err, -max_drot, max_drot)
        return np.array([0.0, 0.0, dRz])

    
    """
    def grip_move(self, obs, open):
        self.isOpen = -1 if open else 1
        if not self.grip_moving:
            self.grip_start = True
            self.grip_moving = True
            
        qvel = obs["robot0_gripper_qvel"][0]
        
        if self.grip_start:
            if qvel > 0.00000001:
                self.grip_start = False
        else:
            if qvel <= 0.0000001:
                self.grip_moving = False
        print(f"Gripper moving: {self.grip_moving}, Gripper start: {self.grip_start}, qvel: {qvel}")
    """
    
    #Brute force version of grip_move
    def grip_move(self, obs, open: bool):
        self.isOpen = -1 if open else 1

        # init on first call of a grip action
        if not self.grip_moving:
            self.grip_moving = True
            self.grip_start = True
            self.last_qpos = obs["robot0_gripper_qpos"][0]
            self.still_count = 0
            self.grip_steps = 0

        qpos = obs["robot0_gripper_qpos"][0]
        qvel = obs["robot0_gripper_qvel"][0]
        dq = abs(qpos - self.last_qpos)

        # Fast completion if we're already basically there
        if open and qpos >= self.grip_open_thresh:
            self.grip_start = False
            self.grip_moving = False
            self.last_qpos = qpos
            return

        if (not open) and qpos <= self.grip_close_thresh:
            self.grip_start = False
            self.grip_moving = False
            self.last_qpos = qpos
            return

        # Lock 1: detect motion start
        if self.grip_start and dq > self.grip_pos_eps:
            self.grip_start = False

        # Lock 2: detect motion stop (stable for a few frames)
        stopped_now = (abs(qvel) < self.grip_vel_eps) and (dq < self.grip_pos_eps)
        self.still_count = self.still_count + 1 if stopped_now else 0

        if (not self.grip_start) and (self.still_count >= self.grip_still_needed):
            self.grip_moving = False

        # Timeout so we never get stuck
        self.grip_steps += 1
        if self.grip_steps >= self.grip_max_steps:
            self.grip_start = False
            self.grip_moving = False

        self.last_qpos = qpos
    
    
    
    # MAIN POLICY FUNCTION ------------------------------
    def get_action(self, obs):
        eef_pos  = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]

        if self.round_nut_turn:
            nut_pos  = obs["RoundNut_pos"]
            nut_quat = obs["RoundNut_quat"]
            
            #peg_pos  = obs["RoundPeg_pos"]
            peg_pos  = np.array([0.23, -0.1, 0.85])
            nut_to_eef_key = "RoundNut_to_robot0_eef_pos"
        else:
            nut_pos  = obs["SquareNut_pos"]
            nut_quat = obs["SquareNut_quat"]
            
            #peg_pos  = obs["SquarePeg_pos"]
            peg_pos  = np.array([0.23, 0.1, 0.85])
            nut_to_eef_key = "SquareNut_to_robot0_eef_pos"

        action = np.zeros(7)

        # Default: keep current target position, and keep current yaw
        position_target = self.controller.target[0:3].copy()
        #yaw_target = self.yaw_from_quat(eef_quat)   # scalar
        yaw_target = self.yaw_setpoint
        rot_override = None

        # -------------------- Stage handling ------------------------
            
        #print(f"Round Quat: {obs['RoundNut_quat']}, Square Quat: {obs['SquareNut_quat']}, current quat: {nut_quat}")
        if self.stage == 0:
            # rotate toward nut yaw (just set yaw target)
            position_target = self.initial_eef_pos.copy()
            yaw_target = self.yaw_from_quat(nut_quat)
            self.yaw_setpoint = yaw_target

        elif self.stage == 1:
            # move to handle position (set position target)
            position_target = self.compute_handle_offset(nut_pos, nut_quat, eef_pos, handle_offset=0.07)
            position_target[2] = 1.0
            #print(f"Stage 1: move to handle position {position_target}")
        elif self.stage == 2:
            # descend to nut height at handle
            position_target = self.compute_handle_offset(nut_pos, nut_quat, eef_pos, handle_offset=0.07)
            position_target[2] = nut_pos[2]
        elif self.stage == 3:
            self.grip_move(obs, open=False)
            
        elif self.stage == 4:
            if self.nut_to_eef_offset is None:
                self.nut_to_eef_offset = obs[nut_to_eef_key].copy()
            position_target = self.initial_eef_pos.copy()
        
        elif self.stage == 5:
            yaw_target = self.wrap_pi(self.yaw_from_quat(self.initial_eef_quat) + np.pi)  # turn 180 degrees
            self.yaw_setpoint = yaw_target
            # force offset recompute after rotation
            self.nut_to_eef_offset = None
            
        elif self.stage == 6:
            position_target = self.compute_handle_offset(peg_pos, nut_quat, eef_pos, handle_offset=0.07)
            position_target[2] = 1.0   # travel high
        
        elif self.stage == 7:
            position_target[2] = 0.9  # descend to peg height

        elif self.stage == 8:
            self.grip_move(obs, open=True)

        
        elif self.stage == 9:
            position_target = self.initial_eef_pos.copy()
            # Hard reset pose / orientation before starting the next nut
            yaw_target = self.initial_yaw
            self.yaw_setpoint = yaw_target
            self.nut_to_eef_offset = None
            self.isOpen = -1
            # Also reset full orientation (pitch / roll can drift)
            rot_err = rotvec_error(eef_quat, self.initial_eef_quat)
            rot_override = np.clip(1.5 * rot_err, -0.2, 0.2)
            
        #--------------------------------------------------------------
        
        
        # ---------------- Update controller target --------------------
        if self.setTarget:
            self.controller.reset(target=position_target)
            self.setTarget = False

        # PID uses CURRENT position to compute action toward its internal target
        action[0:3] = self.controller.update(eef_pos, dt=1)
        action[0:3] = np.clip(action[0:3], -self.max_dpos, self.max_dpos)


        # Yaw controller expects a scalar yaw
        if rot_override is not None:
            action[3:6] = rot_override
        else:
            action[3:6] = self.yaw_step_action(eef_quat, yaw_target)

        action[6] = self.isOpen
        
        if self.stage == 6:
            print(f"Peg pos: {peg_pos}, EEF pos: {eef_pos}, Target pos: {position_target}, real target: {self.controller.target[0:3]}")
        #--------------------------------------------------------------
        

        # ---------------- Stage handling ------------------------------
        
        done = False
        pos_done = np.linalg.norm(position_target - eef_pos) < 0.015
        yaw_err = self.wrap_pi(yaw_target - self.yaw_from_quat(eef_quat))
        # 180° symmetry: fold error into [-pi/2, pi/2]
        if yaw_err > np.pi / 2:
            yaw_err -= np.pi
        elif yaw_err < -np.pi / 2:
            yaw_err += np.pi
        yaw_done = abs(yaw_err) < 0.15
        grip_done = not(self.grip_start or self.grip_moving)

        rotation_step = {0,5}
        translation_step = {1,2,4,6,7, 9}
        gripper_step = {3}
        
        if self.stage == 6:
            if abs(nut_pos[0] - peg_pos[0]) < 0.02 and abs(nut_pos[1] - peg_pos[1]) < 0.02:
                pos_done = True
        
        if self.stage == 8:
            done = pos_done and grip_done
        elif self.stage in rotation_step:
            done = yaw_done
        elif self.stage in translation_step:
            done = pos_done
        elif self.stage in gripper_step:
            done = grip_done
            
        if self.stage in rotation_step:
            done = yaw_done
        elif self.stage in translation_step:
            done = pos_done
        elif self.stage in gripper_step:
            done = grip_done

        
        print(f"Stage {self.stage} | Pos done: {pos_done} | Yaw done: {yaw_done} | Grip done: {grip_done} | Overall done: {done}")
        
        if done:
            # After finishing the round nut sequence, switch to square and restart at stage 0.
            if self.stage == 9 and self.round_nut_turn:
                self.round_nut_turn = False
                self.nut_to_eef_offset = None
                self.stage = 0
            else:
                self.stage += 1
            self.setTarget = True
        
        # --------------------------------------------------------------

        return action


class NutAssemblyPolicyV1(object):
    """
    Policy for the Nut Assembly task.
    Goal: Fit square nut on square peg and round nut on round peg.
    
    Obs keys: ['RoundNut_pos', 'RoundNut_quat', 'RoundNut_to_robot0_eef_pos', 'RoundNut_to_robot0_eef_quat', 'RoundPeg_pos', 
    'SquareNut_pos', 'SquareNut_quat', 'SquareNut_to_robot0_eef_pos', 'SquareNut_to_robot0_eef_quat', 'SquarePeg_pos', 
    'object-state', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_eef_quat_site', 'robot0_gripper_qpos', 'robot0_gripper_qvel', 
    'robot0_joint_acc', 'robot0_joint_pos', 'robot0_joint_pos_cos', 'robot0_joint_pos_sin', 'robot0_joint_vel', 'robot0_proprio-state']
    """
    def __init__(self, obs):
        """
        Args:
            obs (dict): Includes 'SquareNut_pos', 'SquarePeg_pos', etc.
        """
        self.setTarget = True
        self.initial_eef_pos = obs["robot0_eef_pos"]
        self.initial_eef_quat = [0,0,0]
        
        target_set = np.zeros(7)
        target_set[0:3] = obs["robot0_eef_pos"] + np.array([0, 0, 0])
        # Axis-angle delta slot (3D), not a quaternion
        target_set[3:6] = [0, 0, 0]
        target_set[6] = 0  # Placeholder for gripper (not used in PID)
        
        self.controller = PID(kp=1.0, ki=0.05, kd=1.0, target=target_set)
        
        self.stage = 0  # Track the current phase of the policy
        
        
        self.change_orient = False
        self.change_orient_start = False
        
        self.grip_start = False
        self.grip_moving = False
        self.last_grip = obs["robot0_gripper_qpos"][0]  # Track gripper state
        self.grip_open_thresh = 0.03
        self.grip_close_thresh = 0.002
        self.grip_pos_eps = 1e-4
        self.grip_vel_eps = 1e-4
        
        self.print_once = True
        self.handle_offset = 0.07
        
        x0, y0, z0, w0 = obs["robot0_eef_quat"]
        self.initial_yaw = np.arctan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0))
        
        self.square_nut_turn = True
        self.nut_to_eef_offset = None
        
        # Initialize PID controller and assembly sequences here
        pass
        
    def get_action(self, obs):
        """
        Returns:
            np.ndarray: 7D action (Delta-X, Delta-Y, Delta-Z, Axis-Angle [3], Gripper).
        """
        eef_pos = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        
        square_nut_pos = obs["SquareNut_pos"]
        square_peg_pos = obs["SquarePeg_pos"]
        Obs_keys = ['RoundNut_pos', 'RoundNut_quat', 'RoundNut_to_robot0_eef_pos', 'RoundNut_to_robot0_eef_quat', 'RoundPeg_pos', 'SquareNut_pos', 
                    'SquareNut_quat', 'SquareNut_to_robot0_eef_pos', 'SquareNut_to_robot0_eef_quat', 'SquarePeg_pos', 
                    'object-state', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_eef_quat_site', 'robot0_gripper_qpos', 'robot0_gripper_qvel', 
                    'robot0_joint_acc', 'robot0_joint_pos', 'robot0_joint_pos_cos', 'robot0_joint_pos_sin', 'robot0_joint_vel', 'robot0_proprio-state']
        
        """if self.print_once:
            for key in Obs_keys:
                print(f"{key}: {obs[key]}")
                
            print(f"quat: {self.controller.target[3:7].copy()}")
            self.print_once = False"""
        
        def grip_move(open):
            action[6] = -1 if open else 1
            if not self.grip_moving:
                self.grip_start = True
                self.grip_moving = True
                
            qpos = obs["robot0_gripper_qpos"][0]
            qvel = obs["robot0_gripper_qvel"][0]
            delta_grip = abs(self.last_grip - qpos)
            if self.grip_start and delta_grip >= self.grip_pos_eps:
                self.grip_start = False
                
            stalled = abs(qvel) < self.grip_vel_eps and delta_grip < self.grip_pos_eps
            if open:
                if qpos >= self.grip_open_thresh or stalled:
                    self.grip_start = False
                    self.grip_moving = False
            else:
                if qpos <= self.grip_close_thresh or stalled:
                    self.grip_start = False
                    self.grip_moving = False
                
            self.last_grip = qpos
        
        def print_once_stage(stage):
            if self.print_once:
                print(f"stage {stage}")
                print(f"EEF pos: {obs['robot0_eef_pos']}")
                print(f"EEF quat: {obs['robot0_eef_quat']}")
                print(f"target quat: {obs['SquareNut_quat']}")
                print(f"target to robot quat: {obs['SquareNut_to_robot0_eef_quat']}")
                self.print_once = False
                
        def yaw_from_quat(quat):
            x, y, z, w = quat
            return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
        def compute_handle_offset(quat):
            yaw_fwd = yaw_from_quat(quat)
            offset_xy = np.array([self.handle_offset * np.cos(yaw_fwd), self.handle_offset * np.sin(yaw_fwd), 0.0])
            return offset_xy

        def wrap_to_pi(angle):
            return (angle + np.pi) % (2 * np.pi) - np.pi

        def wrap_to_pi_half(angle):
            angle = wrap_to_pi(angle)
            if angle > np.pi / 2:
                angle -= np.pi
            elif angle < -np.pi / 2:
                angle += np.pi
            return angle

        def rotation_control(nut_quat, eef_quat):
            yaw_err = wrap_to_pi_half(yaw_from_quat(nut_quat) - yaw_from_quat(eef_quat))
            if abs(yaw_err) < 0.05:
                yaw_err = 0.0
            yaw_cmd = np.clip(self.controller.kp * 2.0 * yaw_err, -0.2, 0.2)
            return np.array([0.0, 0.0, yaw_cmd]), yaw_err

        
        
        def approach_pos_func(nut_pos, offset):
            return nut_pos + offset
        
        def rotation_control_to_yaw(target_yaw, eef_quat):
            yaw_err = wrap_to_pi(target_yaw - yaw_from_quat(eef_quat))
            if abs(yaw_err) < 0.05:
                yaw_err = 0.0
            yaw_cmd = np.clip(self.controller.kp * 2.0 * yaw_err, -0.2, 0.2)
            return np.array([0.0, 0.0, yaw_cmd]), yaw_err

        
        # Use controller method to update control signal.
        action = np.zeros(7)
        delta_grip = 0
        target_pos = self.controller.target[0:3].copy()
        target_quat = [0, 0, 0]
        yaw_err = 0.0
        
        if self.square_nut_turn:
            nut_position = "SquareNut_pos"
            nut_quat = "SquareNut_quat"
            nut_to_eef_pos_key = "SquareNut_to_robot0_eef_pos"
            peg_position = "SquarePeg_pos"
        else:
            nut_position = "RoundNut_pos"
            nut_quat = "RoundNut_quat"
            nut_to_eef_pos_key = "RoundNut_to_robot0_eef_pos"
            peg_position = "RoundPeg_pos"
        
        if self.stage == 0:
            target_pos = approach_pos_func(obs[nut_position], compute_handle_offset(obs[nut_quat]))
            target_pos[2] = self.initial_eef_pos[2]
            action[6] = -1

            print_once_stage(self.stage)
            #time.sleep(1)
            
        elif self.stage == 1:
            target_quat, yaw_err = rotation_control(obs[nut_quat], eef_quat)
            target_pos = eef_pos.copy()
            self.change_orient = True
            self.change_orient_start = True
            
            print_once_stage(self.stage)
            #time.sleep(1)
            
        elif self.stage == 2:
            target_pos = approach_pos_func(obs[nut_position], compute_handle_offset(obs[nut_quat]))
            print_once_stage(self.stage)
            #time.sleep(1)
            
        elif self.stage == 3:
            #target_quat[2] = 0
            target_pos = approach_pos_func(obs[nut_position], compute_handle_offset(obs[nut_quat]))
            target_pos[2] = obs[nut_position][2]
            print_once_stage(self.stage)
            #time.sleep(1)
        
        elif self.stage == 4:
            grip_move(open=False)
            target_pos = approach_pos_func(obs[nut_position], compute_handle_offset(obs[nut_quat]))
            if self.nut_to_eef_offset is None:
                self.nut_to_eef_offset = obs[nut_to_eef_pos_key].copy()
            print_once_stage(self.stage)
            #time.sleep(1)
        
        elif self.stage == 5:
            target_pos = self.initial_eef_pos.copy()
            print_once_stage(self.stage)
            #time.sleep(1)
        
        elif self.stage == 6:
            target_quat, yaw_err = rotation_control_to_yaw(wrap_to_pi(self.initial_yaw + np.pi), eef_quat) #turn 180 degrees
            target_pos = eef_pos.copy()
            self.change_orient = True
            print_once_stage(self.stage)

        elif self.stage == 7:
            self.nut_to_eef_offset = obs[nut_to_eef_pos_key].copy()
            target_pos = obs[peg_position] + self.nut_to_eef_offset
            target_pos[2] = self.initial_eef_pos[2]
            print_once_stage(self.stage)

        elif self.stage == 8:
            self.nut_to_eef_offset = obs[nut_to_eef_pos_key].copy()
            target_pos = obs[peg_position] + self.nut_to_eef_offset
            action[6] = 1
            print_once_stage(self.stage)

        elif self.stage == 9:
            grip_move(open=True)
            target_pos = eef_pos.copy()
            print_once_stage(self.stage)
        
        elif self.stage == 10:
            target_quat, yaw_err = rotation_control_to_yaw(wrap_to_pi(self.initial_yaw), eef_quat)
            target_pos = eef_pos.copy()
            self.change_orient = True
            self.change_orient_start = True
            print_once_stage(self.stage)
        
        elif self.stage == 11:
            target_pos = self.initial_eef_pos.copy()
            target_quat = [0, 0, 0]
            print_once_stage(self.stage)
        
        elif self.stage > 11:
            self.square_nut_turn = False  # Finished
            self.stage = 0
            self.nut_to_eef_offset = None
            target_pos = approach_pos_func(obs["RoundNut_pos"], compute_handle_offset(obs["RoundNut_quat"]))
            target_pos[2] = self.initial_eef_pos[2]
            action[6] = -1
            self.setTarget = True
            
        if self.setTarget:
            target_set = np.zeros(7)
            target_set[0:3] = target_pos
            target_set[3:6] = target_quat
            self.controller.reset(target=target_set)
            self.print_once = True
            self.setTarget = False
        
        action_output = self.controller.update(eef_pos, dt=1)
        action[0:3] = action_output
        action[3:6] = target_quat  # Directly set orientation part of action
        
        if np.linalg.norm(self.controller.target[0:3] - eef_pos) < 0.01 and self.grip_moving == False and (self.change_orient == False or abs(yaw_err) < 0.05):
            self.stage += 1
            self.setTarget = True
            self.change_orient = False
        else:
            self.change_orient_start = False
            print(f"abs yarr err: {abs(yaw_err)}")
            if self.square_nut_turn:
                print(f"stage: {self.stage}")
                print("Turning Square Nut")
        
        
        return action


'''
Obs keys: ['door_pos', 'door_to_eef_pos', 'handle_pos', 'handle_qpos', 'handle_to_eef_pos', 
            'hinge_qpos', 'object-state', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_eef_quat_site', 
            'robot0_gripper_qpos', 'robot0_gripper_qvel', 'robot0_joint_acc', 'robot0_joint_pos', 'robot0_joint_pos_cos', 
            'robot0_joint_pos_sin', 'robot0_joint_vel', 'robot0_proprio-state']
'''
class DoorPolicy(object):
    """
    Policy for the Door Opening task.
    """
    def __init__(self, obs):
        """
        Args:
            obs (dict): Includes 'door_handle_pos'.
        """
        self.initial_eef_pos = obs["robot0_eef_pos"]
        self.initial_eef_quat = obs["robot0_eef_quat"].copy()
        # Rotation state (initialized lazily on first rotation request)
        self.set_rotation = False
        self.starting_orientation = None
        self.target_orientation = None
        
        target_set = np.zeros(7)
        target_set[0:3] = obs["robot0_eef_pos"] + np.array([0, 0, 0])
        # Axis-angle delta slot (3D), not a quaternion
        target_set[3:6] = [0, 0, 0]
        target_set[6] = 0  # Placeholder for gripper (not used in PID)
        
        
        self.grip_start = False
        self.grip_moving = False
        self.isOpen = -1  # Gripper open
        self.last_qpos = obs["robot0_gripper_qpos"][0]
        self.still_count = 0
        self.grip_steps = 0

        # Gripper completion tuning (prevents stalls on contact)
        self.grip_open_thresh = 0.03
        self.grip_close_thresh = 0.003
        self.grip_pos_eps = 5e-5
        self.grip_vel_eps = 5e-4
        self.grip_still_needed = 2
        self.grip_max_steps = 30

        # Arc / pull bookkeeping so we don't drift upward while opening
        self.arc_height = None
        self.arc_steps = 0
        self.arc_max_steps = 200
        self.handle_turn_steps = 0
        self.handle_turn_max_steps = 200
        
        # Tuned for smoother, damped approach on nut assembly
        self.controller = PID(kp=1.6, ki=0.005, kd=1.2, target=target_set)
        
        self.setTarget = True
        self.stage = 0  # Track the current phase of the policy
        self.final_track_initialized = False
        
        self.max_dpos = 0.4
        self.kp_rot = 2.0
        self.max_drot = 0.3
        self.rot_deadband = 0.05
        
    def grip_move(self, obs, open: bool):
        """
        Robust gripper movement detection:
        - Finishes if we reach the open / close thresholds
        - Finishes if motion starts and then becomes still for a few frames
        - Finishes on timeout so we never stall on contact
        """
        self.isOpen = -1 if open else 1

        # Initialize on first call of a grip action
        if not self.grip_moving:
            self.grip_moving = True
            self.grip_start = True
            self.last_qpos = obs["robot0_gripper_qpos"][0]
            self.still_count = 0
            self.grip_steps = 0

        qpos = obs["robot0_gripper_qpos"][0]
        qvel = obs["robot0_gripper_qvel"][0]
        dq = abs(qpos - self.last_qpos)

        # Fast completion if we're already basically there
        if open and qpos >= self.grip_open_thresh:
            self.grip_start = False
            self.grip_moving = False
            self.last_qpos = qpos
            return

        if (not open) and qpos <= self.grip_close_thresh:
            self.grip_start = False
            self.grip_moving = False
            self.last_qpos = qpos
            return

        # Lock 1: detect motion start
        if self.grip_start and dq > self.grip_pos_eps:
            self.grip_start = False

        # Lock 2: detect motion stop (stable for a few frames)
        stopped_now = (abs(qvel) < self.grip_vel_eps) and (dq < self.grip_pos_eps)
        self.still_count = self.still_count + 1 if stopped_now else 0

        if (not self.grip_start) and (self.still_count >= self.grip_still_needed):
            self.grip_moving = False

        # Timeout so we never get stuck if we clamp something
        self.grip_steps += 1
        if self.grip_steps >= self.grip_max_steps:
            self.grip_start = False
            self.grip_moving = False

        self.last_qpos = qpos

    def _wrap_pi(self, angle: float) -> float:
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def _roll_from_quat(self, quat):
        x, y, z, w = quat
        return np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))

    def _euler_from_quat(self, quat):
        """Return roll, pitch, yaw (radians) from an xyzw quaternion."""
        x, y, z, w = quat

        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))

        sinp = 2 * (w * y - z * x)
        sinp = np.clip(sinp, -1.0, 1.0)
        pitch = np.arcsin(sinp)

        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        return np.array([roll, pitch, yaw])

    def _rotation_step_action(self, eef_quat):
        """PD control in Euler space toward self.target_orientation."""
        if not self.set_rotation or self.target_orientation is None:
            return np.zeros(3), np.zeros(3)

        cur_rpy = self._euler_from_quat(eef_quat)
        rot_err = self._wrap_pi(self.target_orientation - cur_rpy)

        # Apply per-axis deadband
        active = np.abs(rot_err) >= self.rot_deadband
        if not np.any(active):
            return np.zeros(3), rot_err

        rot_cmd = np.clip(self.kp_rot * rot_err, -self.max_drot, self.max_drot)
        rot_cmd = rot_cmd * active
        return rot_cmd, rot_err

    def handle_rotation(self, eef_quat, x_deg: float, y_deg: float, z_deg: float):
        """
        Rotate by the specified degrees about world X/Y/Z relative to the
        orientation when this is first called.
        """
        if not self.set_rotation:
            self.starting_orientation = self._euler_from_quat(eef_quat)
            self.set_rotation = True

        delta_rpy = np.deg2rad(np.array([x_deg, y_deg, z_deg], dtype=float))
        self.target_orientation = self._wrap_pi(self.starting_orientation + delta_rpy)

        return self._rotation_step_action(eef_quat)
        
    def get_action(self, obs):
        """
        Returns:
            np.ndarray: 7D action (Delta-X, Delta-Y, Delta-Z, Axis-Angle [3], Gripper).
        """
        action = np.zeros(7)
        eef_pos  = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        handle_pos = obs["handle_pos"]


        target = np.zeros(7)
        
        target[0:3] = eef_pos.copy()
        target[3:6] = [0, 0, 0]
        target[6] = -1  # keep gripper open
        
        done = False
        rot_err = np.zeros(3)
        arc_stages = {5}
        # --------------------- Stage handling ------------------------ 
        if self.stage == 0:
            action[3:6], rot_err = self.handle_rotation(eef_quat, -90.0, 0.0, 0.0)
        elif self.stage == 1:
            target[0:3] = handle_pos + np.array([0.0,  0.1, 0.0])
        elif self.stage == 2:
            target[0:3] = handle_pos + np.array([0.0, -0.02, 0.0])
        elif self.stage == 3:
            self.grip_move(obs, open=False)
        elif self.stage == 4:
            # Turn the handle: move slightly down and toward the robot in +X
            target[0:3] = handle_pos + np.array([0.1, 0.00, -0.1])
            # Apply a pitch rotation to help turn the handle
            action[3:6], rot_err = self.handle_rotation(eef_quat, 0.0, -90.0, 0.0)
        elif self.stage == 5:
            # Pull the door: follow the handle while holding a fixed height
            if self.arc_height is None:
                self.arc_height = eef_pos[2]
            target[0:3] = handle_pos + np.array([0.22, 0.20, 0.0])
            target[2] = self.arc_height
        elif self.stage == 6:
            print("Door opened, stopping policy.")
            
            
        #--------------------------------------------------------------
        

        if self.setTarget:
            self.controller.reset(target=target)
            self.setTarget = False
        elif self.stage in arc_stages:
            # Keep updating the arc target without resetting PID integrators
            self.controller.target[0:3] = target[0:3]

        # PID uses CURRENT position to compute action toward its internal target
        action[0:3] = self.controller.update(eef_pos, dt=1)
        action[0:3] = np.clip(action[0:3], -self.max_dpos, self.max_dpos)
        action[6] = self.isOpen
        
        
        rotation_step = {0}
        translation_step = {1, 2, 5}
        handle_turn_step = {4}
        gripper_step = {3}
        if self.stage in rotation_step:
            done = np.all(np.abs(rot_err) < self.rot_deadband)
        elif self.stage in translation_step:
            tol = 0.01
            if self.stage in arc_stages:
                tol = 0.04
            pos_done = np.linalg.norm(self.controller.target[0:3] - eef_pos) < tol
            done = pos_done
        elif self.stage in handle_turn_step:
            pos_done = np.linalg.norm(self.controller.target[0:3] - eef_pos) < 0.03
            rot_done = np.all(np.abs(rot_err) < 0.10)
            done = pos_done and rot_done
        elif self.stage in gripper_step:
            grip_done = not(self.grip_start or self.grip_moving)
            done = grip_done    
            
        if self.stage in handle_turn_step:
            self.handle_turn_steps += 1
            if self.handle_turn_steps >= self.handle_turn_max_steps:
                done = True

        if self.stage in arc_stages:
            self.arc_steps += 1
            if self.arc_steps >= self.arc_max_steps:
                done = True
                
        
        if done:
            # Capture a fixed height after we've turned the handle
            if self.stage == 4:
                self.arc_height = eef_pos[2]
                self.arc_steps = 0
                self.handle_turn_steps = 0
            self.stage += 1
            self.setTarget = True
            self.set_rotation = False  # reset rotation state for next stage

        print(
            f"Stage: {self.stage} | Target rpy: {self.target_orientation}, eef_pos: {eef_pos}, target pos: {self.controller.target[0:3]}, done: {done}"
        )

        return action
