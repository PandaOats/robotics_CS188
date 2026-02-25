import numpy as np
import robosuite as suite
import cv2
import robosuite.utils.camera_utils as cu
from scipy.spatial.transform import Rotation as R
from robosuite.utils.placement_samplers import UniformRandomSampler

# Import policies for robot control
try:
    from policies import LiftPolicy, MoveToPolicy
except ImportError:
    print("Warning: 'policies' module not found.")

# Camera viewpoints used for calibration
VIEWPOINTS = ["frontview", "agentview", "sideview"]

"""
Hand-eye camera calibration for a simulated robot arm (robosuite).
Complete the functions marked with TODO to implement hand-eye calibration.
"""

# ==============================================================================
# TASK 1: Detect Red Cube in Image 
# ==============================================================================

def detect_red_blob(input_image):
    """
    Detects the largest red-colored blob in an RGB image using HSV thresholding.
    
    Args:
        input_image: RGB image as numpy array (H x W x 3), values in range [0, 255]
    
    Returns:
        (cx, cy): Tuple of integers representing the center pixel coordinates,
                  or None if no red blob is found
    
    """
    if input_image is None:
        return None

    if input_image.ndim != 3 or input_image.shape[2] != 3:
        return None

    # RGB -> HSV.
    image_uint8 = np.clip(input_image, 0, 255).astype(np.uint8)
    hsv_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV)

    # Red wrap
    lower_mask_1 = np.array([0, 100, 50], dtype=np.uint8)
    upper_mask_1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_mask_2 = np.array([170, 100, 50], dtype=np.uint8)
    upper_mask_2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv_image, lower_mask_1, upper_mask_1)
    mask2 = cv2.inRange(hsv_image, lower_mask_2, upper_mask_2)
    red_mask = mask1 | mask2
    kernel = np.ones((3, 3), dtype=np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 20.0:
        return None

    moments = cv2.moments(largest_contour)
    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


# ==============================================================================
# TASK 2: Convert Pixel to 3D Camera Coordinates 
# ==============================================================================

def pixel_to_camera3d(x, y, depth_image, cam_intrinsics):
    """
    Converts a 2D pixel coordinate to a 3D point in the camera coordinate frame.
    
    Args:
        x: Pixel x-coordinate (column index, integer)
        y: Pixel y-coordinate (row index, integer)
        depth_image: Depth map as numpy array (H x W), values in meters
        cam_intrinsics: Dictionary with keys 'fx', 'fy', 'cx', 'cy'
                        fx, fy: focal lengths in pixels
                        cx, cy: principal point coordinates in pixels
    
    Returns:
        np.array([X, Y, Z]): 3D point in camera frame (meters), or None if invalid
    
    Camera Coordinate System:
        - Origin at camera optical center
        - X-axis: right
        - Y-axis: down
        - Z-axis: forward (into the scene)
    
    Pinhole Camera Model:
        x = (X * fx / Z) + cx  -->  X = (x - cx) * Z / fx
        y = (Y * fy / Z) + cy  -->  Y = (y - cy) * Z / fy
        Z = depth value at pixel (x, y)
    
    Hints:
        - Access depth as: depth_image[y, x] (row-major indexing)
        - Handle the case where z is a numpy array: use z.item()
        - Return None for invalid pixels or depth values
    """
    
    if depth_image is None or cam_intrinsics is None:
        return None

    if depth_image.ndim == 3:
        depth_image = depth_image.squeeze()
    if depth_image.ndim != 2:
        return None

    h, w = depth_image.shape
    if not (0 <= x < w and 0 <= y < h):
        return None

    z = depth_image[y, x]
    if isinstance(z, np.ndarray):
        z = z.item()

    # Reject invalid / extreme depths to reduce outlier correspondences.
    if not np.isfinite(z) or z <= 0.0 or z < 0.2 or z > 3.0:
        return None

    fx = cam_intrinsics.get("fx", None)
    fy = cam_intrinsics.get("fy", None)
    cx = cam_intrinsics.get("cx", None)
    cy = cam_intrinsics.get("cy", None)
    if any(v is None for v in (fx, fy, cx, cy)):
        return None
    if fx == 0 or fy == 0:
        return None

    X = (x - cx) * z / fx
    Y = (y - cy) * z / fy
    Z = z
    point = np.array([X, Y, Z], dtype=np.float64)
    if not np.isfinite(point).all():
        return None
    return point


# ==============================================================================
# TASK 3: Generate Calibration Waypoints 
# ==============================================================================

def generate_calibration_waypoints(eef_quat, num_x=3, num_y=3, num_z=3, num_rot=2):
    """
    Generates waypoints for hand-eye calibration by sampling positions and orientations.
    
    Args:
        eef_quat: Current end-effector orientation as quaternion [x, y, z, w]
        num_x, num_y, num_z: Number of position samples in each dimension
        num_rot: Number of orientation samples (rotations around Z-axis)
    
    Returns:
        waypoints: List of waypoint dictionaries, each containing:
                   {'pos': [x, y, z], 'ori': [qx, qy, qz, qw]}
    
    Sampling Strategy:
        - Positions: Sample a 3D grid around the cube's position
          - X: [-0.10, 0.10] relative to cube
          - Y: [-0.15, 0.15] relative to cube
          - Z: [cube_z + 0.08, cube_z + 0.15] (above cube)
        - Orientations: Apply delta rotations to current end-effector orientation
          - Rotate around Z-axis: 0°, 90°, 180°, 270° (evenly spaced by num_rot)
        
    Hints:
        - Total waypoints = num_x * num_y * num_z * num_rot
        - Use scipy.spatial.transform.Rotation for rotation math
        - Quaternion format: [x, y, z, w] (scipy convention)
    
    Note: You can modify this function signature as long as it's compatible
          with the run_hand_eye_calibration() function below.
    """
    waypoints = []

    # Keep waypoints inside a conservative, reachable workspace to avoid
    # repeated "stuck" poses that hurt calibration quality.
    x_values = np.linspace(-0.08, 0.08, num_x)
    y_values = np.linspace(-0.12, 0.12, num_y)
    z_values = np.linspace(0.88, 0.94, num_z)

    base_rot = R.from_quat(np.asarray(eef_quat, dtype=np.float64))
    # Use milder Z rotations than full 180 deg flips for stability while grasping.
    z_angles = np.linspace(-np.pi / 6.0, np.pi / 6.0, num_rot)

    for x in x_values:
        for y in y_values:
            for z in z_values:
                for angle in z_angles:
                    delta_rot = R.from_euler("z", angle)
                    target_quat = (delta_rot * base_rot).as_quat()
                    waypoints.append({
                        "pos": [float(x), float(y), float(z)],
                        "ori": target_quat,
                    })

    return waypoints


# ==============================================================================
# TASK 4: Kabsch Algorithm for Rigid Transformation 
# ==============================================================================

def solve_for_rigid_transformation(inpts, outpts):
    """
    Computes the optimal rigid transformation T such that outpts ≈ T @ inpts.
    Uses the Kabsch algorithm to find rotation and translation.
    
    Args:
        inpts: Source points as numpy array (N x 3) - points in camera frame
        outpts: Target points as numpy array (N x 3) - points in robot frame
    
    Returns:
        T: 4x4 homogeneous transformation matrix such that:
           outpts[i] ≈ (T @ [inpts[i], 1])[0:3] for all i
    
    Implementation Hints:
        - Use np.linalg.svd() for SVD (returns U, S, Vt where Vt = V^T)
        - Use np.linalg.det() to check determinant
        - Initialize T as np.eye(4) and fill in R and t
        - Handle edge case: if len(inpts) != len(outpts), return identity
    
    Expected Calibration Error:
        - Mean error: < 0.03 meters (excellent)
        - Max error:  < 0.10 meters
    """
    
    T = np.eye(4)

    if inpts is None or outpts is None:
        return T

    src = np.asarray(inpts, dtype=np.float64)
    dst = np.asarray(outpts, dtype=np.float64)

    if src.ndim != 2 or dst.ndim != 2:
        return T
    if src.shape[1] != 3 or dst.shape[1] != 3:
        return T
    if src.shape[0] != dst.shape[0] or src.shape[0] < 3:
        return T
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        return T

    def _fit_kabsch(a, b):
        Ta = np.eye(4)
        a_cent = np.mean(a, axis=0)
        b_cent = np.mean(b, axis=0)
        a0 = a - a_cent
        b0 = b - b_cent
        H = a0.T @ b0
        U, _, Vt = np.linalg.svd(H)
        R_mat = Vt.T @ U.T
        if np.linalg.det(R_mat) < 0:
            Vt[-1, :] *= -1
            R_mat = Vt.T @ U.T
        t = b_cent - R_mat @ a_cent
        Ta[:3, :3] = R_mat
        Ta[:3, 3] = t
        return Ta

    def _residuals(Ta, a, b):
        a_h = np.hstack([a, np.ones((len(a), 1))])
        b_hat = (a_h @ Ta.T)[:, :3]
        return np.linalg.norm(b_hat - b, axis=1)

    # Initial fit on all points
    T_all = _fit_kabsch(src, dst)
    res_all = _residuals(T_all, src, dst)

    # Robust fit with lightweight RANSAC
    n = src.shape[0]
    rng = np.random.default_rng(0)
    best_inliers = None
    best_count = 0
    best_err = np.inf
    iters = min(200, max(50, 10 * n))
    inlier_thresh = 0.03

    if n >= 6:
        for _ in range(iters):
            idx = rng.choice(n, size=3, replace=False)
            T_try = _fit_kabsch(src[idx], dst[idx])
            res = _residuals(T_try, src, dst)
            inliers = res < inlier_thresh
            cnt = int(np.sum(inliers))
            if cnt < 3:
                continue
            err = float(np.mean(res[inliers]))
            if cnt > best_count or (cnt == best_count and err < best_err):
                best_count = cnt
                best_err = err
                best_inliers = inliers

    if best_inliers is not None and np.sum(best_inliers) >= 3:
        T = _fit_kabsch(src[best_inliers], dst[best_inliers])
    else:
        # Fallback to all points (or mildly trimmed inlier set from all-point fit)
        robust_thresh = max(0.02, float(np.median(res_all) + 2.0 * np.std(res_all)))
        keep = res_all < robust_thresh
        if np.sum(keep) >= 3:
            T = _fit_kabsch(src[keep], dst[keep])
        else:
            T = T_all

    return T


# ==============================================================================
# TASK 5: Fine-Tune Calibration Offset (10 points)
# ==============================================================================

def get_calibration_offset():
    """
    Returns a 3D offset vector to compensate for systematic calibration errors.
    
    This offset is added to the detected target position before sending to the
    robot controller. Tune this empirically by observing robot behavior.
    
    Returns:
        offset: numpy array [dx, dy, dz] in meters (robot base frame)
    """
    
    # TODO: Tune this offset based on your calibration results
    # I'm pretty sure I could've kept this 0
    return np.array([0.002, -0.001, -0.018], dtype=np.float64)


# ==============================================================================
# HELPER FUNCTIONS (Already Implemented - Do Not Modify)
# ==============================================================================

def get_real_depth_map(sim, depth_buffer):
    """
    Converts normalized depth buffer to metric depth using Robosuite's official function.
    
    Args:
        sim: MuJoCo simulation object
        depth_buffer: Normalized depth array from observation (values in [0, 1])
    
    Returns:
        Real depth in meters
    """
    return cu.get_real_depth_map(sim, depth_buffer)


def depth_to_point_cloud_vectorized(depth_image, cam_intrinsics):
    """
    Vectorized conversion of entire depth map to 3D point cloud in camera frame.
    Uses your pixel_to_camera3d logic but operates on all pixels at once.
    """
    if depth_image.ndim == 3:
        depth_image = depth_image.squeeze()
    
    h, w = depth_image.shape
    
    fx, fy = cam_intrinsics['fx'], cam_intrinsics['fy']
    cx, cy = cam_intrinsics['cx'], cam_intrinsics['cy']

    # Generate pixel grid
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    u = u.flatten()
    v = v.flatten()
    z = depth_image.flatten()
    
    # Filter invalid depths
    valid_mask = (z > 0.1) & (z < 10.0) & np.isfinite(z)
    u, v, z = u[valid_mask], v[valid_mask], z[valid_mask]
    
    if len(z) == 0:
        return np.array([]).reshape(0, 3)
    
    # Back-project to 3D
    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    z_cam = z
    
    points = np.stack([x_cam, y_cam, z_cam], axis=1)
    
    # Remove inf/nan
    valid_points = np.isfinite(points).all(axis=1)
    points = points[valid_points]
    
    return points


def merge_point_clouds(obs, cam_intrinsics_dict, transforms_dict, sim):
    """
    Merges point clouds from all calibrated cameras into robot base frame.
    Used by test.py to create a unified 3D scene representation.
    """
    merged_points = []

    for cam_name in transforms_dict.keys():
        depth_key = cam_name + '_depth'
        if depth_key not in obs:
            continue
            
        depth_buffer = obs[depth_key].copy()
        depth_img = get_real_depth_map(sim, depth_buffer)
        depth_img = cv2.flip(depth_img, 0)
        
        if depth_img.ndim == 3: 
            depth_img = depth_img.squeeze()
        
        valid_depths = depth_img[(depth_img > 0.1) & (depth_img < 10.0)]
        if len(valid_depths) < 100:
            continue
        
        points_cam = depth_to_point_cloud_vectorized(depth_img, cam_intrinsics_dict[cam_name])
        
        if len(points_cam) == 0:
            continue
        
        if not np.isfinite(points_cam).all():
            valid_mask = np.isfinite(points_cam).all(axis=1)
            points_cam = points_cam[valid_mask]
            
        if len(points_cam) == 0:
            continue
            
        # Transform to robot frame using calibrated transform
        ones = np.ones((points_cam.shape[0], 1))
        points_homo = np.hstack([points_cam, ones])
        
        T = transforms_dict[cam_name]
        points_robot_homo = points_homo @ T.T
        points_robot = points_robot_homo[:, :3]
        
        if not np.isfinite(points_robot).all():
            continue
        
        merged_points.append(points_robot)
        
    if merged_points:
        cloud = np.vstack(merged_points)
        
        # Remove outliers
        valid_mask = (
            (np.abs(cloud[:, 0]) < 2.0) &
            (np.abs(cloud[:, 1]) < 2.0) &
            (cloud[:, 2] > 0.0) &
            (cloud[:, 2] < 2.0)
        )
        cloud = cloud[valid_mask]
        
        return cloud
        
    return None


def get_intrinsics(env, camera_names, width=256, height=256):
    """
    Extracts camera intrinsic parameters from the simulation.
    Returns dictionary mapping camera names to intrinsic parameters.
    """
    intrinsics = {}
    for name in camera_names:
        K = cu.get_camera_intrinsic_matrix(
            sim=env.sim, 
            camera_name=name, 
            camera_height=height, 
            camera_width=width
        )
        
        intrinsics[name] = {
            "fx": K[0, 0],
            "fy": K[1, 1],
            "cx": K[0, 2],
            "cy": K[1, 2]
        }
    return intrinsics


def visualize_point_cloud(points, target=None):
    """
    Visualizes 3D point cloud using Open3D.
    Useful for debugging calibration results.
    """
    import open3d as o3d
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd = pcd.voxel_down_sample(voxel_size=0.01)

    pts = np.asarray(pcd.points)
    z_vals = pts[:, 2]
    
    z_min, z_max = 0.75, 1.2
    z_norm = np.clip((z_vals - z_min) / (z_max - z_min), 0, 1)
    
    colors = np.zeros((len(pts), 3))
    colors[:, 0] = z_norm
    colors[:, 2] = 1 - z_norm
    pcd.colors = o3d.utility.Vector3dVector(colors)

    geometries = [pcd]
    
    base_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.3, origin=[0, 0, 0]
    )
    geometries.append(base_frame)

    if target is not None:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
        sphere.translate(target)
        sphere.paint_uniform_color([0.0, 1.0, 0.0])
        geometries.append(sphere)

    o3d.visualization.draw_geometries(geometries)


# ==============================================================================
# MAIN CALIBRATION ROUTINE 
# ==============================================================================

def run_hand_eye_calibration(verbose=True):
    """
    Main calibration routine that orchestrates the entire process.
    
    Process:
        1. Create simulation environment with fixed cube placement
        2. Calculate camera intrinsics
        3. Pick up the cube using LiftPolicy
        4. Move cube to calibration waypoints
        5. Detect red blob and record correspondences
        6. Solve for camera-to-robot transforms using Kabsch
        7. Verify calibration quality
        8. Save transforms to .npy files
    
    Returns:
        transforms_dict: Camera-to-robot transformation matrices
        cam_intrinsics_dict: Camera intrinsic parameters
    """
    # Setup environment with fixed cube placement for reproducibility
    placement_initializer = UniformRandomSampler(
        name="ObjectSampler",
        mujoco_objects=None,
        x_range=[0.0, 0.0],   # Fixed X position
        y_range=[0.0, 0.0],   # Fixed Y position
        rotation=0.0,
        rotation_axis='z',
        ensure_object_boundary_in_range=False,
        ensure_valid_placement=True,
        reference_pos=np.array([0, 0, 0.8]),
        z_offset=0.01,
    )

    env = suite.make(
        env_name="Lift", 
        robots="Panda",  
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=VIEWPOINTS, 
        camera_depths=True,
        placement_initializer=placement_initializer,
        ignore_done=True
    )

    img_height, img_width = 256, 256
    cam_intrinsics_dict = get_intrinsics(env, VIEWPOINTS, img_height, img_width)

    if verbose:
        print("Camera intrinsics calculated.")

    # Phase 1: Pick up the cube
    obs = env.reset()
    policy = LiftPolicy(obs['cube_pos'])
    
    if verbose:
        print("Lifting cube for calibration...")
    
    while True:
        action = policy.get_action_lowdim(obs)
        obs, reward, _, _ = env.step(action)
        if reward == 1.0:
            break

    # Phase 2: Data collection at waypoints
    data_store = {name: {'cam': [], 'rob': []} for name in VIEWPOINTS}
    
    waypoints = generate_calibration_waypoints(obs["robot0_eef_quat"])

    print(f"Collecting data at {len(waypoints)} waypoints...")

    for i, waypoint in enumerate(waypoints):
        movto_policy = MoveToPolicy(waypoint)
        
        # Move to waypoint
        for a_i in range(50):
            eef_pos = obs["robot0_eef_pos"]
            eef_quat = obs["robot0_eef_quat"]
            action = movto_policy.get_action(eef_pos, eef_quat)
            obs, _, _, _ = env.step(action)
        
        # Detect cube in each camera view
        for cam_name in VIEWPOINTS:
            rgb = obs[cam_name+'_image'].copy()
            rgb = cv2.flip(rgb, 0)
            rgb_display = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

            blob_uv = detect_red_blob(rgb)
            
            if blob_uv:
                cv2.circle(rgb_display, blob_uv, 10, (0, 255, 0), 2)
                
                depth_buffer = obs[cam_name+'_depth'].copy()
                depth = get_real_depth_map(env.sim, depth_buffer)
                depth = cv2.flip(depth, 0)
                
                if depth.ndim == 3:
                    depth = depth.squeeze()
                
                target_cam = pixel_to_camera3d(
                    blob_uv[0], blob_uv[1], depth, cam_intrinsics_dict[cam_name]
                )
                
                if target_cam is not None:
                    data_store[cam_name]['cam'].append(target_cam)
                    data_store[cam_name]['rob'].append(obs["robot0_eef_pos"])
                    
                    if verbose:
                        depth_val = depth[blob_uv[1], blob_uv[0]]
                        print(f"{cam_name} point {len(data_store[cam_name]['cam'])}: "
                              f"pixel={blob_uv}, depth={depth_val:.3f}m")
                else:
                    if verbose:
                        print(f"{cam_name}: Invalid depth at {blob_uv}")
            else:
                if verbose:
                    print(f"{cam_name}: No blob at waypoint {i+1}")

            if verbose:
                cv2.imshow(f'Calibration: {cam_name}', rgb_display)
                cv2.waitKey(50)

    if verbose:
        cv2.destroyAllWindows()

    # Phase 3: Solve for transformations
    transforms_dict = {}
    for cam_name in VIEWPOINTS:
        cam_pts = np.array(data_store[cam_name]['cam'])
        rob_pts = np.array(data_store[cam_name]['rob'])
        
        if len(cam_pts) >= 3:
            if verbose:
                print(f"\nSolving transform for {cam_name} using {len(cam_pts)} points...")
            
            T = solve_for_rigid_transformation(cam_pts, rob_pts)
            transforms_dict[cam_name] = T
            np.save(f"T_{cam_name}.npy", T)
            
            if verbose:
                print(f"  Translation: {T[:3, 3]}")
        else:
            print(f"Failed to calibrate {cam_name} (insufficient points)")

    # Phase 4: Verification
    if verbose:
        print("\n=== CALIBRATION VERIFICATION ===")
    
    for cam_name in VIEWPOINTS:
        if cam_name not in transforms_dict:
            continue
            
        cam_pts = np.array(data_store[cam_name]['cam'])
        rob_pts = np.array(data_store[cam_name]['rob'])
        T = transforms_dict[cam_name]
        
        # Transform camera points to robot frame
        cam_pts_homo = np.hstack([cam_pts, np.ones((len(cam_pts), 1))])
        cam_pts_in_robot = cam_pts_homo @ T.T
        cam_pts_in_robot = cam_pts_in_robot[:, :3]
        
        # Calculate reprojection error
        errors = np.linalg.norm(cam_pts_in_robot - rob_pts, axis=1)
        
        if verbose:
            print(f"{cam_name}:")
            print(f"  Mean error: {np.mean(errors):.4f}m")
            print(f"  Max error:  {np.max(errors):.4f}m")
            print(f"  Num points: {len(cam_pts)}")
            
            if np.mean(errors) > 0.05:
                print(f"  ⚠️  WARNING: High calibration error!")

    return transforms_dict, cam_intrinsics_dict


if __name__ == "__main__":
    run_hand_eye_calibration(verbose=True)