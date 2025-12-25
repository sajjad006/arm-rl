import pybullet as p
import pybullet_data
import time
import math

# ------------------------------
# Connect to PyBullet GUI
# ------------------------------
physics_client = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetDebugVisualizerCamera(
    cameraDistance=1.2,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0.3]
)

# ------------------------------
# Basic physics setup
# ------------------------------
p.setGravity(0, 0, -9.81)
p.setTimeStep(1.0 / 240.0)

# ------------------------------
# Load ground
# ------------------------------
plane_id = p.loadURDF("plane.urdf")

# ------------------------------
# Load your arm URDF
# ------------------------------
arm_id = p.loadURDF(
    "assets/arm/arm.urdf",
    basePosition=[0, 0, 0],
    useFixedBase=True,
    flags=p.URDF_USE_SELF_COLLISION
)

print(f"Arm loaded with body ID: {arm_id}")

# ------------------------------
# Print joint info
# ------------------------------
print("\n--- JOINT INFO ---")
num_joints = p.getNumJoints(arm_id)

for i in range(num_joints):
    info = p.getJointInfo(arm_id, i)
    joint_name = info[1].decode("utf-8")
    joint_type = info[2]
    joint_lower = info[8]
    joint_upper = info[9]

    print(f"[{i}] {joint_name} | type={joint_type} | limits=({joint_lower}, {joint_upper})")

# ------------------------------
# Enable motor control (velocity)
# ------------------------------
controlled_joints = []
for i in range(num_joints):
    joint_type = p.getJointInfo(arm_id, i)[2]
    if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
        controlled_joints.append(i)

print("\nControllable joints:", controlled_joints)

# ------------------------------
# Simple motion test loop
# ------------------------------
print("\nMoving joints slowly to test stability...")

t = 0.0
while True:
    for j in controlled_joints:
        p.setJointMotorControl2(
            bodyUniqueId=arm_id,
            jointIndex=j,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=0.2 * math.sin(t),
            force=100
        )

    p.stepSimulation()
    time.sleep(1.0 / 240.0)
    t += 0.01
