import numpy as np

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



class PID:
    def __init__(self, kp, ki, kd, target):
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.target = target
        self.integral = np.zeros_like(target)
        self.previous_error = np.zeros_like(target)
        
    def reset(self, target=None):
        # Reset internal error history
        if target is not None:
            self.target = target
        self.integral = np.zeros_like(self.target)
        self.previous_error = np.zeros_like(self.target)
        
    
    def get_error(self):
        # Return magnitude of last error
        return np.linalg.norm(self.target - self.previous_error)

    def update(self, current_pos, dt):
        # Compute and return control signal
        """
        output = self.kp * (self.target - current_pos) + self.kd * (current_pos - self.previous_error) / dt + self.ki * self.integral * dt
        self.integral += (self.target - current_pos) * dt
        self.previous_error = current_pos
        return output
        """

        """
        output = self.kp * (self.target - current_pos) + self.kd * (self.previous_error - current_pos) / dt + self.ki * self.integral * dt
        self.integral += (self.target - current_pos) * dt
        self.previous_error = current_pos
        """
        
        target = self.target
        #change later if orientation matters
        if target.shape != current_pos.shape:
            target = target[: current_pos.shape[0]]
            self.integral = self.integral[: current_pos.shape[0]]
            self.previous_error = self.previous_error[: current_pos.shape[0]]
            
        current_error = target - current_pos
        output = self.kp * current_error + self.kd * (current_error - self.previous_error) / dt + self.ki * self.integral * dt
        self.integral += current_error * dt
        self.previous_error = current_error
        
        return output
    
    def update_rotation(self, current_orient, dt):
        target = self.target[3:6]
        max_drot = 0.5  # max angular change per step
        err = rotvec_error(current_orient, target)          # 3D axis-angle error
        drot = np.clip(self.kp * err, -max_drot, max_drot)
        return drot
