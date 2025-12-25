import pybullet as p
import pybullet_data
import gymnasium as gym
import numpy as np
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

        self.time_step = 1. / 240.
        p.setTimeStep(self.time_step)

        self._load_world()
        self._setup_joints()
        self._setup_camera()

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(len(self.arm_joints) + 1,),
            dtype=np.float32
        )

        self.observation_space = gym.spaces.Dict({
            "rgb": gym.spaces.Box(0, 255, (128, 128, 3), np.uint8),
            "depth": gym.spaces.Box(0.0, 5.0, (128, 128, 1), np.float32),
            "joints": gym.spaces.Box(
                -np.pi, np.pi,
                shape=(len(self.arm_joints) + 2,),
                dtype=np.float32
            )
        })

        # Velocity limits
        self.ARM_MAX_VEL = 0.5
        self.GRIPPER_MAX_VEL = 0.04
        self.MAX_FORCE = 50.0

    def _load_world(self):
        p.resetSimulation()
        self.plane = p.loadURDF("plane.urdf")

        self.arm_id = p.loadURDF(
            "assets/arm/arm.urdf",
            basePosition=[0, 0, 0],
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION
        )

        self.object_id = p.loadURDF(
            "cube.urdf",
            basePosition=[0.5, 0, 0.05],
            globalScaling=0.04
        )

    def _setup_joints(self):
        self.control_joints = []
        self.joint_info = {}

        for i in range(p.getNumJoints(self.arm_id)):
            info = p.getJointInfo(self.arm_id, i)
            joint_type = info[2]
            joint_name = info[1].decode()

            if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
                self.control_joints.append(i)
                self.joint_info[i] = joint_name

        assert len(self.control_joints) >= 2, "Need at least 2 joints for gripper"

        self.left_finger = self.control_joints[-2]
        self.right_finger = self.control_joints[-1]

        self.arm_joints = self.control_joints[:-2]

        print("Arm joints:", self.arm_joints)
        print("Left finger:", self.left_finger, self.joint_info[self.left_finger])
        print("Right finger:", self.right_finger, self.joint_info[self.right_finger])

    # def _setup_camera(self):
    #     self.cam_width = 128
    #     self.cam_height = 128
    #     self.fov = 60
    #     self.near = 0.01
    #     self.far = 5.0

    #     self.view_matrix = p.computeViewMatrix(
    #         cameraEyePosition=[0.2, -0.5, 0.4],
    #         cameraTargetPosition=[0.4, 0, 0.1],
    #         cameraUpVector=[0, 0, 1]
    #     )

    #     self.proj_matrix = p.computeProjectionMatrixFOV(
    #         self.fov, 1.0, self.near, self.far
    #     )
    def _setup_camera(self):
        self.cam_width = 128
        self.cam_height = 128
        self.fov = 55
        self.near = 0.01
        self.far = 3.0

        # Camera slightly above and behind arm base
        self.cam_position = [0.35, -0.35, 0.45]
        self.cam_target   = [0.45,  0.00, 0.05]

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
            self.cam_width, self.cam_height,
            self.view_matrix, self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )

        rgb = np.reshape(img[2], (self.cam_height, self.cam_width, 4))[:, :, :3]
        depth = np.reshape(img[3], (self.cam_height, self.cam_width))
        depth = self.far * self.near / (self.far - (self.far - self.near) * depth)
        return rgb, depth[..., None]

    def reset(self, seed=None):
        super().reset(seed=seed)

        for j in self.control_joints:
            p.resetJointState(self.arm_id, j, 0.0)

        pos = [np.random.uniform(0.3, 0.6),
               np.random.uniform(-0.2, 0.2),
               0.05]
        p.resetBasePositionAndOrientation(self.object_id, pos, [0, 0, 0, 1])

        rgb, depth = self._get_camera_obs()
        joints = self._get_joint_angles()

        return {"rgb": rgb, "depth": depth, "joints": joints}, {}

    def step(self, action):
        # Arm joints
        for i, joint in enumerate(self.arm_joints):
            p.setJointMotorControl2(
                self.arm_id, joint,
                p.VELOCITY_CONTROL,
                targetVelocity=action[i] * self.ARM_MAX_VEL,
                force=self.MAX_FORCE
            )

        # Gripper (symmetric)
        grip_cmd = action[-1]
        p.setJointMotorControl2(
            self.arm_id, self.left_finger,
            p.VELOCITY_CONTROL,
            targetVelocity=grip_cmd * self.GRIPPER_MAX_VEL,
            force=self.MAX_FORCE
        )
        p.setJointMotorControl2(
            self.arm_id, self.right_finger,
            p.VELOCITY_CONTROL,
            targetVelocity=-grip_cmd * self.GRIPPER_MAX_VEL,
            force=self.MAX_FORCE
        )

        for _ in range(10):
            p.stepSimulation()
            if self.render_gui:
                time.sleep(self.time_step)

        rgb, depth = self._get_camera_obs()
        joints = self._get_joint_angles()
        reward, done = self._compute_reward()

        return {"rgb": rgb, "depth": depth, "joints": joints}, reward, done, False, {}

    def _get_joint_angles(self):
        return np.array(
            [p.getJointState(self.arm_id, j)[0] for j in self.control_joints],
            dtype=np.float32
        )

    def _compute_reward(self):
        reward = 0.0
        success = False

        obj_pos = np.array(p.getBasePositionAndOrientation(self.object_id)[0])
        left_pos = np.array(p.getLinkState(self.arm_id, self.left_finger)[0])
        right_pos = np.array(p.getLinkState(self.arm_id, self.right_finger)[0])
        grip_pos = 0.5 * (left_pos + right_pos)

        distance = np.linalg.norm(grip_pos - obj_pos)
        reward += -np.tanh(3.0 * distance)

        reward += -0.5 * abs(grip_pos[2] - obj_pos[2])

        in_contact = (
            len(p.getContactPoints(self.arm_id, self.object_id, self.left_finger)) +
            len(p.getContactPoints(self.arm_id, self.object_id, self.right_finger))
        ) > 0

        if in_contact:
            reward += 0.2

        if in_contact and distance < 0.05:
            reward += 0.3

        if obj_pos[2] > 0.15 and distance < 0.06:
            reward += 2.0
            success = True

        if len(p.getContactPoints(self.arm_id, self.plane)) > 0:
            reward -= 1.0

        reward -= 0.01

        return reward, success
