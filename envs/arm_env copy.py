import pybullet as p
import pybullet_data
import gymnasium as gym
import numpy as np
import cv2
import time

class ArmEnv(gym.Env):
    def __init__(self, render=True):
        super().__init__()

        self.render_gui = render
        self.physics_client = p.connect(
            p.GUI if render else p.DIRECT
        )

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Simulation params
        self.time_step = 1. / 240.
        p.setTimeStep(self.time_step)

        # Load world
        self._load_world()

        # Discover joints
        self._setup_joints()

        # Camera parameters
        self._setup_camera()

        # Action space: joint velocity control
        self.action_space = gym.spaces.Box(
            low=-0.05, high=0.05,
            # low=-1.57, high=1.57,
            shape=(len(self.control_joints),),
            dtype=np.float32
        )

        # Observation space (RGB-D + joint angles)
        self.observation_space = gym.spaces.Dict({
            "rgb": gym.spaces.Box(
                0, 255, shape=(128, 128, 3), dtype=np.uint8
            ),
            "depth": gym.spaces.Box(
                0.0, 5.0, shape=(128, 128, 1), dtype=np.float32
            ),
            "joints": gym.spaces.Box(
                -np.pi, np.pi,
                shape=(len(self.control_joints),),
                dtype=np.float32
            )
        })

    def _load_world(self):
        p.resetSimulation()

        self.plane = p.loadURDF("plane.urdf")

        # Load arm
        self.arm_id = p.loadURDF(
            "assets/arm/arm.urdf",
            basePosition=[0, 0, 0],
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION
        )

        # Load object (randomized later)
        self.object_id = p.loadURDF(
            "cube.urdf",
            basePosition=[0.5, 0, 0.05],
            globalScaling=0.04   # 4 cm cube
        )

    def _setup_joints(self):
        self.control_joints = []
        self.joint_info = {}

        for i in range(p.getNumJoints(self.arm_id)):
            info = p.getJointInfo(self.arm_id, i)
            joint_type = info[2]
            joint_name = info[1].decode("utf-8")

            if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
                self.control_joints.append(i)
                self.joint_info[i] = joint_name

        print("Controllable joints:", self.joint_info)

    def _setup_camera(self):
        self.cam_width = 128
        self.cam_height = 128
        self.fov = 60
        self.near = 0.01
        self.far = 5.0

        self.cam_target = [0.4, 0, 0.1]
        self.cam_position = [0.2, -0.5, 0.4]

        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=self.cam_position,
            cameraTargetPosition=self.cam_target,
            cameraUpVector=[0, 0, 1]
        )

        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=1.0,
            nearVal=self.near,
            farVal=self.far
        )
    
    def _get_camera_obs(self):
        img = p.getCameraImage(
            width=self.cam_width,
            height=self.cam_height,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )

        rgb = np.reshape(img[2], (self.cam_height, self.cam_width, 4))[:, :, :3]
        depth = np.reshape(img[3], (self.cam_height, self.cam_width))

        # Convert depth buffer to meters
        depth = self.far * self.near / (self.far - (self.far - self.near) * depth)
        depth = depth[..., None]

        return rgb.astype(np.uint8), depth.astype(np.float32)


    def reset(self, seed=None):
        super().reset(seed=seed)

        # Reset joints
        for j in self.control_joints:
            p.resetJointState(self.arm_id, j, 0.0)

        # Randomize object position
        pos = [
            np.random.uniform(0.3, 0.6),
            np.random.uniform(-0.2, 0.2),
            0.05
        ]
        p.resetBasePositionAndOrientation(
            self.object_id, pos, [0, 0, 0, 1]
        )

        rgb, depth = self._get_camera_obs()
        joints = self._get_joint_angles()

        return {
            "rgb": rgb,
            "depth": depth,
            "joints": joints
        }, {}

    def step(self, action):
        for idx, joint in enumerate(self.control_joints):
            p.setJointMotorControl2(
                bodyUniqueId=self.arm_id,
                jointIndex=joint,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=action[idx],
                force=5.0
            )

        # Step simulation
        for _ in range(10):
            p.stepSimulation()
            if self.render_gui:
                time.sleep(self.time_step)

        rgb, depth = self._get_camera_obs()
        joints = self._get_joint_angles()

        reward, done = self._compute_reward()

        print (reward, action)

        return {
            "rgb": rgb,
            "depth": depth,
            "joints": joints
        }, reward, done, False, {}

    def _get_joint_angles(self):
        angles = []
        for j in self.control_joints:
            angles.append(p.getJointState(self.arm_id, j)[0])
        return np.array(angles, dtype=np.float32)

    def _compute_reward(self):
        reward = 0.0
        success = False

        # -------------------------------------------------
        # Ground truth states
        # -------------------------------------------------
        obj_pos, _ = p.getBasePositionAndOrientation(self.object_id)
        obj_pos = np.array(obj_pos)

        left_pos = np.array(
            p.getLinkState(self.arm_id, self.left_finger)[0]
        )
        right_pos = np.array(
            p.getLinkState(self.arm_id, self.right_finger)[0]
        )

        # Virtual gripper center
        grip_pos = 0.5 * (left_pos + right_pos)

        # -------------------------------------------------
        # 1. Distance reward (MAIN DRIVER)
        # -------------------------------------------------
        distance = np.linalg.norm(grip_pos - obj_pos)

        # Smooth shaping (strong gradient when far, gentle near)
        reward_dist = -np.tanh(3.0 * distance)
        reward += reward_dist

        # -------------------------------------------------
        # 2. Height alignment reward (prevents ground scraping)
        # -------------------------------------------------
        height_error = abs(grip_pos[2] - obj_pos[2])
        reward_height = -0.5 * height_error
        reward += reward_height

        # -------------------------------------------------
        # 3. Finger–object contact reward
        # -------------------------------------------------
        left_contacts = p.getContactPoints(
            self.arm_id, self.object_id, self.left_finger
        )
        right_contacts = p.getContactPoints(
            self.arm_id, self.object_id, self.right_finger
        )

        in_contact = (len(left_contacts) + len(right_contacts)) > 0
        reward_contact = 0.2 if in_contact else 0.0
        reward += reward_contact

        # -------------------------------------------------
        # 4. Hold reward (object stays between fingers)
        # -------------------------------------------------
        reward_hold = 0.0
        if in_contact and distance < 0.05:
            reward_hold = 0.3
        reward += reward_hold

        # -------------------------------------------------
        # 5. Lift reward + SUCCESS condition
        # -------------------------------------------------
        lifted = obj_pos[2] > 0.15          # lift threshold
        stable = distance < 0.06            # object stays near grip center

        if lifted and stable:
            reward += 2.0
            success = True

        # -------------------------------------------------
        # 6. Collision penalties
        # -------------------------------------------------

        # Ground collision
        ground_contacts = p.getContactPoints(self.arm_id, self.plane)
        if len(ground_contacts) > 0:
            reward -= 1.0

        # Self collision
        self_contacts = [
            c for c in p.getContactPoints(self.arm_id)
            if c[1] == self.arm_id and c[2] == self.arm_id
        ]
        if len(self_contacts) > 0:
            reward -= 0.5

        # -------------------------------------------------
        # 7. Time penalty (prevents stalling)
        # -------------------------------------------------
        reward -= 0.01

        return reward, success
