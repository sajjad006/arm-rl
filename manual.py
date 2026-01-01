import pybullet as p
import pybullet_data
import time

# -------------------- CONNECT --------------------
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# -------------------- LOAD WORLD --------------------
plane = p.loadURDF("plane.urdf")

robot = p.loadURDF(
    "assets/arm/arm.urdf",
    basePosition=[0, 0, 0],
    useFixedBase=True
)

# -------------------- LOAD OBJECT --------------------
cube = p.loadURDF(
    "cube.urdf",
    basePosition=[0.5, 0.5, 0.5],
    globalScaling=0.1
)

# Increase cube friction
p.changeDynamics(cube, -1, lateralFriction=1.0)

# -------------------- JOINT MAP --------------------
joint_map = {}
for i in range(p.getNumJoints(robot)):
    info = p.getJointInfo(robot, i)
    joint_map[info[1].decode()] = i

# Print joint names once
print("\nJOINT MAP")
for name, idx in joint_map.items():
    print(name, "->", idx)

# -------------------- INITIAL POSITIONS --------------------
joint_positions = {
    "rotating_base_joint": 0.0,
    "shoulder_joint": -0.6,
    "elbow_joint": 1.0,
    "differential_joint": 0.0,
    "differential_rotation_joint": 0.0,
    "actuator1_joint": 0.0,   # open
    "actuator2_joint": 0.0
}

for j, pos in joint_positions.items():
    p.resetJointState(robot, joint_map[j], pos)

# -------------------- CONTROL PARAMETERS --------------------
STEP = 0.03
GRIP_STEP = 0.002

# -------------------- KEY MAP --------------------
keymap = {
    ord('n'): ("rotating_base_joint", +STEP),
    ord('m'): ("rotating_base_joint", -STEP),

    ord('y'): ("shoulder_joint", +STEP),
    ord('h'): ("shoulder_joint", -STEP),

    ord('e'): ("elbow_joint", +STEP),
    ord('d'): ("elbow_joint", -STEP),

    ord('r'): ("differential_joint", +STEP),
    ord('f'): ("differential_joint", -STEP),

    ord('t'): ("differential_rotation_joint", +STEP),
    ord('g'): ("differential_rotation_joint", -STEP),

    ord('o'): ("actuator1_joint", -GRIP_STEP),  # close
    ord('p'): ("actuator2_joint", +GRIP_STEP),

    ord('k'): ("actuator1_joint", +GRIP_STEP),  # open
    ord('l'): ("actuator2_joint", -GRIP_STEP),
}

# -------------------- SIM LOOP --------------------
print("\nCONTROLS:")
print("Base: N/M | Shoulder: Y/H | Elbow: E/D")
print("Diff: R/F | Wrist: T/G")
print("Gripper close: O/P | Gripper open: K/L")

while True:
    keys = p.getKeyboardEvents()

    for k, (joint, delta) in keymap.items():
        if k in keys and keys[k] & p.KEY_IS_DOWN:
            joint_positions[joint] += delta

            # Enforce joint limits
            info = p.getJointInfo(robot, joint_map[joint])
            lower, upper = info[8], info[9]
            if lower < upper:
                joint_positions[joint] = max(
                    min(joint_positions[joint], upper),
                    lower
                )

            p.setJointMotorControl2(
                robot,
                joint_map[joint],
                p.POSITION_CONTROL,
                targetPosition=joint_positions[joint],
                force=200
            )

    p.stepSimulation()
    time.sleep(1 / 240)
