
import os, time, math, random
import pybullet as p
import pybullet_data

URDF_PATH = "robot.urdf"

STEP_HZ = 240
DT = 1.0 / STEP_HZ
GRAVITY = -9.81

# --- Heading / direction ---
# World axes: red=X, green=Y, blue=Z
FORWARD_AXIS = "x"   # "x" or "y" in WORLD frame (red or green direction)
FORWARD_SIGN = +1    # flip to -1 if it walks backwards
FRONT_YAW = math.radians(+45.0)  # makes "front" between two legs; flip sign if needed

# --- Rubble mound ---
NUM_BLOCKS = 200
BLOCK_HALF_EXTENTS = [0.012, 0.012, 0.012]
DROP_CENTER_LOCAL = [0.55, 0.0]
DROP_SPREAD = [0.18, 0.18]
DROP_HEIGHT_RANGE = [0.20, 0.60]

GROUND_FRICTION = 1.1
BLOCK_FRICTION = 0.9
ROBOT_FRICTION = 1.2
SETTLE_STEPS = 240 * 2

# --- Better gait tuning ---
GAIT_HZ = 1.6            # faster than before
STANCE_FRAC = 0.62       # fraction of cycle in stance (push) vs swing (lift+place)

MAX_VEL = 14.0
FORCE_STANCE = 18.0
FORCE_SWING = 6.0

# Joint magnitudes (radians)
HIP_SWING = 0.35         # joint _a small stabilizing swing
SWEEP_FWD = 0.95         # joint _b forward/back sweep
LIFT_UP = 0.85           # joint _c lift during swing
LIFT_DOWN = 0.30         # joint _c lower during stance (keeps contact)

# Small biases (helps keep feet planted)
B_BIAS = 0.05
C_BIAS = -0.08

# Yaw damping
ANTI_YAW = 0.35

def rot2d(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * x - s * y, s * x + c * y)

def build_joint_map(robot_id):
    jm = {}
    for j in range(p.getNumJoints(robot_id)):
        name = p.getJointInfo(robot_id, j)[1].decode("utf-8")
        jm[name] = j
    return jm

def detect_leg_prefixes(jm):
    legs = []
    for k in jm.keys():
        if k.startswith("leg") and k.endswith("_a"):
            legs.append(k[:-2])
    def keyfn(s):
        digits = "".join(c for c in s if c.isdigit())
        return int(digits) if digits else 999
    return sorted(set(legs), key=keyfn)

def tripod_groups(leg_prefixes):
    A, B = [], []
    for leg in leg_prefixes:
        digits = "".join(c for c in leg if c.isdigit())
        if not digits:
            continue
        n = int(digits)
        (A if n % 2 == 1 else B).append(leg)
    return A, B

def smoothstep(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)

def gait_phase(t, phase):
    # u in [0,1)
    u = (t * GAIT_HZ + phase) % 1.0
    stance = (u < STANCE_FRAC)
    if stance:
        s = u / STANCE_FRAC          # 0..1 in stance
    else:
        s = (u - STANCE_FRAC) / (1.0 - STANCE_FRAC)  # 0..1 in swing
    return stance, s

def targets_for_leg(t, phase):
    stance, s = gait_phase(t, phase)

    if stance:
        # STANCE: keep foot down (small lift), sweep backward to push body forward
        s2 = smoothstep(s)
        b = FORWARD_SIGN * ( +SWEEP_FWD * (1.0 - 2.0 * s2) )  # + to - over stance
        c = (LIFT_DOWN * 0.0) + C_BIAS
        a = HIP_SWING * math.sin(2 * math.pi * (t * GAIT_HZ + phase)) * 0.25
        F = FORCE_STANCE
    else:
        # SWING: lift foot, move forward, place down
        s2 = smoothstep(s)
        b = FORWARD_SIGN * ( -SWEEP_FWD + 2.0 * SWEEP_FWD * s2 )  # - to + over swing
        # lift arc: up mid-swing
        lift = math.sin(math.pi * s2)  # 0->1->0
        c = (LIFT_UP * lift) + C_BIAS
        a = HIP_SWING * math.sin(2 * math.pi * (t * GAIT_HZ + phase)) * 0.35
        F = FORCE_SWING

    # small bias in sweep to avoid perfect symmetry
    b += B_BIAS
    return a, b, c, F

def set_leg(robot_id, jm, leg_prefix, phase, t):
    a, b, c, F = targets_for_leg(t, phase)
    for suf, target in (("_a", a), ("_b", b), ("_c", c)):
        name = f"{leg_prefix}{suf}"
        if name not in jm:
            continue
        j = jm[name]
        p.setJointMotorControl2(
            robot_id, j,
            controlMode=p.POSITION_CONTROL,
            targetPosition=target,
            force=F,
            maxVelocity=MAX_VEL,
        )

def stabilize_yaw(robot_id):
    if ANTI_YAW <= 0:
        return
    lin, ang = p.getBaseVelocity(robot_id)
    p.resetBaseVelocity(
        robot_id,
        linearVelocity=lin,
        angularVelocity=[ang[0], ang[1], (1.0 - ANTI_YAW) * ang[2]],
    )

def spawn_blocks_batched(drop_center_world_xy, batch=25):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=BLOCK_HALF_EXTENTS)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=BLOCK_HALF_EXTENTS)

    created = 0
    while created < NUM_BLOCKS:
        n = min(batch, NUM_BLOCKS - created)
        for _ in range(n):
            x = drop_center_world_xy[0] + random.uniform(-DROP_SPREAD[0], DROP_SPREAD[0])
            y = drop_center_world_xy[1] + random.uniform(-DROP_SPREAD[1], DROP_SPREAD[1])
            z = random.uniform(DROP_HEIGHT_RANGE[0], DROP_HEIGHT_RANGE[1])

            yaw = random.uniform(-math.pi, math.pi)
            pitch = random.uniform(-0.5, 0.5)
            roll = random.uniform(-0.5, 0.5)
            orn = p.getQuaternionFromEuler([roll, pitch, yaw])

            bid = p.createMultiBody(
                baseMass=0.04,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[x, y, z],
                baseOrientation=orn,
            )
            p.changeDynamics(bid, -1, lateralFriction=BLOCK_FRICTION, rollingFriction=0.002, spinningFriction=0.002)

        created += n
        for _ in range(8):
            p.stepSimulation()
        print(f"Spawned {created}/{NUM_BLOCKS} blocks")

def settle(steps):
    for i in range(steps):
        p.stepSimulation()
        if i % 240 == 0 and i > 0:
            print(f"settled {i}/{steps}")

def draw_forward_arrow(robot_id, yaw_world):
    pos, _ = p.getBasePositionAndOrientation(robot_id)
    x0, y0, z0 = pos

    # Arrow direction based on chosen world axis, then rotated by FRONT_YAW
    if FORWARD_AXIS == "x":
        fx, fy = (1.0, 0.0)
    else:
        fx, fy = (0.0, 1.0)
    fx *= FORWARD_SIGN
    fy *= FORWARD_SIGN

    # rotate by yaw_world
    dx, dy = rot2d(fx, fy, yaw_world)

    x1 = x0 + 0.25 * dx
    y1 = y0 + 0.25 * dy
    p.addUserDebugLine([x0, y0, z0 + 0.06], [x1, y1, z0 + 0.06], [1, 0, 0], 3, lifeTime=0.12)

def main():
    p.connect(p.GUI)
    p.setRealTimeSimulation(0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    p.resetSimulation()
    p.setGravity(0, 0, GRAVITY)
    p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=250, enableConeFriction=1)

    plane = p.loadURDF("plane.urdf")
    p.changeDynamics(plane, -1, lateralFriction=GROUND_FRICTION)

    p.setAdditionalSearchPath(os.getcwd())

    robot_id = p.loadURDF(
        URDF_PATH,
        basePosition=[0.0, 0.0, 0.30],
        baseOrientation=p.getQuaternionFromEuler([0, 0, FRONT_YAW]),
        useFixedBase=False,
        flags=p.URDF_USE_SELF_COLLISION,
    )

    # friction on all links
    for link in range(-1, p.getNumJoints(robot_id)):
        p.changeDynamics(robot_id, link, lateralFriction=ROBOT_FRICTION)

    jm = build_joint_map(robot_id)
    legs = detect_leg_prefixes(jm)
    triA, triB = tripod_groups(legs)

    print("Detected legs:", legs)
    print("Tripod A:", triA)
    print("Tripod B:", triB)
    print("Tip: flip FORWARD_SIGN or FRONT_YAW sign to correct direction.")

    # mound "in front"
    cx, cy = rot2d(DROP_CENTER_LOCAL[0], DROP_CENTER_LOCAL[1], FRONT_YAW)
    spawn_blocks_batched([cx, cy], batch=25)
    settle(SETTLE_STEPS)

    t0 = time.time()
    while True:
        t = time.time() - t0

        # Tripod phasing
        for leg in triA:
            set_leg(robot_id, jm, leg, 0.0, t)
        for leg in triB:
            set_leg(robot_id, jm, leg, 0.5, t)  # 180° shift in normalized phase

        stabilize_yaw(robot_id)
        draw_forward_arrow(robot_id, FRONT_YAW)

        p.stepSimulation()
        time.sleep(DT)

if __name__ == "__main__":
    main()
