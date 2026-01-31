# quad_calibrate_stand_then_walk.py
# Fixes "base touching ground / flopping" by doing TWO things:
#   (1) Interactive STAND calibration sliders (12 sliders: leg1..4 x a,b,c)
#   (2) Uses that STAND pose as the baseline, then adds a small pull/push gait on top.
#
# How to use:
#   - Run this script with robot.urdf + assets/ in same folder.
#   - First, keep MODE=0 (Calibrate). Use sliders until the robot stands with feet under it.
#   - Then set MODE=1 (Walk). It will classify front/back using the STAND pose and start walking.
#
# Notes:
#   - Self-collision is OFF by default (often causes flopping with mesh URDFs).
#   - Per-leg sign auto-calibration is used so sliders mean "the same direction" per leg.

import os, time, math
import pybullet as p
import pybullet_data

URDF_PATH = "robot.urdf"

STEP_HZ = 240
DT = 1.0 / STEP_HZ
GRAVITY = -9.81

# Joint suffixes
HIP   = "_a"
SWEEP = "_b"
KNEE  = "_c"

# Spawn/physics stability
SPAWN_Z = 0.60
USE_SELF_COLLISION = False

PLANE_FRICTION = 1.0
ROBOT_FRICTION = 1.9

# Motor limits
MAX_VEL = 12.0

# Auto-calibration nudge
DELTA = 0.25
DESIRED_FWD = (1.0, 0.0, 0.0)  # base +X

# Gait (small, stable deltas layered on your calibrated stand)
GAIT_HZ = 0.70

# These are *deltas* added to your calibrated STAND pose
HIP_SWING_FWD_DELTA   = +0.18
HIP_STANCE_BACK_DELTA = -0.12

SWEEP_SWING_FWD_DELTA = +0.25
SWEEP_STANCE_BACK_DELTA = -0.30

KNEE_LIFT_DELTA = -0.25    # lift relative to stand (sign-cal handles direction)
KNEE_STANCE_DELTA = 0.0

# Forces
F_STAND = 140.0
F_HOLD  = 95.0
F_STANCE = 130.0
F_SWING  = 60.0


# -------------------------
# Helpers
# -------------------------
def build_joint_map(robot_id):
    jm = {}
    for j in range(p.getNumJoints(robot_id)):
        name = p.getJointInfo(robot_id, j)[1].decode("utf-8")
        jm[name] = j
    return jm

def base_T_world(robot_id):
    pos, orn = p.getBasePositionAndOrientation(robot_id)
    inv_pos, inv_orn = p.invertTransform(pos, orn)
    return inv_pos, inv_orn

def world_to_base(robot_id, world_pt):
    inv_pos, inv_orn = base_T_world(robot_id)
    base_pt, _ = p.multiplyTransforms(inv_pos, inv_orn, world_pt, [0,0,0,1])
    return base_pt

def link_pos_base(robot_id, link_index):
    ls = p.getLinkState(robot_id, link_index, computeForwardKinematics=True)
    return world_to_base(robot_id, ls[0])

def reset_all_joints(robot_id):
    for j in range(p.getNumJoints(robot_id)):
        p.resetJointState(robot_id, j, 0.0, 0.0)

def dot(a,b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def set_pos(robot_id, jid, target, force):
    p.setJointMotorControl2(
        robot_id, jid,
        controlMode=p.POSITION_CONTROL,
        targetPosition=target,
        force=force,
        maxVelocity=MAX_VEL
    )

def clamp01(x):
    return max(0.0, min(1.0, x))

def smoothstep(x):
    x = clamp01(x)
    return x*x*(3 - 2*x)

def lerp(a,b,t):
    return a + (b-a)*t


# -------------------------
# Auto sign calibration per leg
# -------------------------
def calibrate_leg_signs(robot_id, jm, leg):
    names = {"hip": f"{leg}{HIP}", "sweep": f"{leg}{SWEEP}", "knee": f"{leg}{KNEE}"}
    for v in names.values():
        if v not in jm:
            raise RuntimeError(f"Missing joint {v}")

    j_hip   = jm[names["hip"]]
    j_sweep = jm[names["sweep"]]
    j_knee  = jm[names["knee"]]

    # PyBullet: link index == joint index for the child link
    foot_link = j_knee

    reset_all_joints(robot_id)
    p.stepSimulation()
    neutral = link_pos_base(robot_id, foot_link)

    # Sweep sign: + should move foot forward in base X
    reset_all_joints(robot_id)
    p.resetJointState(robot_id, j_sweep, +DELTA); p.stepSimulation()
    plus = link_pos_base(robot_id, foot_link)
    p.resetJointState(robot_id, j_sweep, -DELTA); p.stepSimulation()
    minus = link_pos_base(robot_id, foot_link)
    d = (plus[0]-minus[0], plus[1]-minus[1], plus[2]-minus[2])
    sweep_sign = +1.0 if dot(d, DESIRED_FWD) > 0 else -1.0

    # Knee sign: + should lift (increase base Z)
    reset_all_joints(robot_id)
    p.resetJointState(robot_id, j_knee, +DELTA); p.stepSimulation()
    z_plus = link_pos_base(robot_id, foot_link)[2]
    p.resetJointState(robot_id, j_knee, -DELTA); p.stepSimulation()
    z_minus = link_pos_base(robot_id, foot_link)[2]
    knee_sign = +1.0 if (z_plus - z_minus) > 0 else -1.0

    # Hip sign: + should move outward (left +Y, right -Y)
    reset_all_joints(robot_id)
    y0 = neutral[1]
    p.resetJointState(robot_id, j_hip, +DELTA); p.stepSimulation()
    y_plus = link_pos_base(robot_id, foot_link)[1]
    p.resetJointState(robot_id, j_hip, -DELTA); p.stepSimulation()
    y_minus = link_pos_base(robot_id, foot_link)[1]
    dy = y_plus - y_minus
    desired_outward = +1.0 if y0 >= 0 else -1.0
    hip_sign = +1.0 if (dy * desired_outward) > 0 else -1.0

    reset_all_joints(robot_id)
    return {"hip": hip_sign, "sweep": sweep_sign, "knee": knee_sign}, neutral, foot_link


def classify_front_back_from_pose(robot_id, jm, legs, foot_link_of_leg):
    """Classify front/back based on foot positions IN BASE frame at the current pose."""
    foot_pos = {}
    for leg in legs:
        foot_pos[leg] = link_pos_base(robot_id, foot_link_of_leg[leg])

    # Take 2 most-forward by x as "front"
    legs_sorted = sorted(legs, key=lambda L: foot_pos[L][0], reverse=True)
    front = legs_sorted[:2]
    rear = legs_sorted[2:]
    # left/right label for sequencing
    front_left, front_right = sorted(front, key=lambda L: foot_pos[L][1], reverse=True)
    return front, rear, front_left, front_right, foot_pos


# -------------------------
# Sliders
# -------------------------
def make_sliders(legs):
    # slider ranges are wide because your model axes are weird; you will tune.
    sliders = {}
    for leg in legs:
        sliders[(leg, "a")] = p.addUserDebugParameter(f"{leg}_a (hip)",  -2.5,  2.5,  0.0)
        sliders[(leg, "b")] = p.addUserDebugParameter(f"{leg}_b (sweep)",-2.5,  2.5,  0.0)
        sliders[(leg, "c")] = p.addUserDebugParameter(f"{leg}_c (knee)", -2.5,  2.5,  0.0)
    sliders[("mode","mode")] = p.addUserDebugParameter("MODE 0=CALIBRATE, 1=WALK", 0.0, 1.0, 0.0)
    sliders[("walk","speed")] = p.addUserDebugParameter("WALK speed (GAIT_HZ)", 0.2, 1.4, GAIT_HZ)
    return sliders

def read_stand_from_sliders(sliders, legs):
    stand = {}
    for leg in legs:
        stand[leg] = {
            "a": p.readUserDebugParameter(sliders[(leg,"a")]),
            "b": p.readUserDebugParameter(sliders[(leg,"b")]),
            "c": p.readUserDebugParameter(sliders[(leg,"c")]),
        }
    mode = p.readUserDebugParameter(sliders[("mode","mode")])
    speed = p.readUserDebugParameter(sliders[("walk","speed")])
    return stand, mode, speed


def apply_pose(robot_id, jm, signs, stand, force):
    for leg, ang in stand.items():
        ja = jm.get(f"{leg}{HIP}")
        jb = jm.get(f"{leg}{SWEEP}")
        jc = jm.get(f"{leg}{KNEE}")
        if ja is not None: set_pos(robot_id, ja, signs[leg]["hip"]   * ang["a"], force)
        if jb is not None: set_pos(robot_id, jb, signs[leg]["sweep"] * ang["b"], force)
        if jc is not None: set_pos(robot_id, jc, signs[leg]["knee"]  * ang["c"], force)


# -------------------------
# Gait layered on calibrated stand
# -------------------------
def gait_targets(t, phase, is_swing):
    """
    phase in [0,1) per leg group.
    Returns deltas (da, db, dc) to add to stand.
    """
    u = (t * phase + 0.0) % 1.0  # not used; we treat phase externally

def step_window(u, stance_frac=0.60):
    """Return (is_stance, u01) where u01 is within stance or swing."""
    if u < stance_frac:
        return True, u / stance_frac
    return False, (u - stance_frac) / (1.0 - stance_frac)

def leg_deltas(u01, is_stance):
    if is_stance:
        s = smoothstep(u01)
        da = lerp(+0.00, HIP_STANCE_BACK_DELTA, s)
        db = lerp(+0.00, SWEEP_STANCE_BACK_DELTA, s)
        dc = KNEE_STANCE_DELTA
        F  = F_STANCE
    else:
        s = smoothstep(u01)
        da = lerp(+0.00, HIP_SWING_FWD_DELTA, s)
        db = lerp(+0.00, SWEEP_SWING_FWD_DELTA, s)
        # lift most of swing, place near end
        dc = KNEE_LIFT_DELTA if s < 0.80 else lerp(KNEE_LIFT_DELTA, 0.0, (s-0.80)/0.20)
        F  = F_SWING
    return da, db, dc, F


def apply_walk(robot_id, jm, signs, stand, front, rear, t, gait_hz):
    """
    Simple alternating groups:
      - Group 0: FRONT stance + REAR swing
      - Group 1: REAR stance + FRONT swing
    This gives "front pull + rear push together" during stance windows.
    """
    u = (t * gait_hz) % 1.0
    # Two half-cycles
    group0 = (u < 0.5)
    u_half = (u / 0.5) if group0 else ((u - 0.5) / 0.5)

    # Within each half, stance lasts 60% for the stance group
    stance_frac = 0.62

    # Determine which set is stance/swing this half
    if group0:
        stance_set = front
        swing_set  = rear
    else:
        stance_set = rear
        swing_set  = front

    # Apply deltas
    for leg in front + rear:
        base_a = stand[leg]["a"]
        base_b = stand[leg]["b"]
        base_c = stand[leg]["c"]

        if leg in stance_set:
            is_stance, u01 = True, u_half  # treat entire half as stance progression
        else:
            is_stance, u01 = False, u_half

        # Convert to stance/swing subprogress with stance_frac
        is_st, uu = step_window(u01, stance_frac=stance_frac)
        # For stance_set we want stance (push/pull) most of the time; for swing_set we want swing most of the time.
        # So invert mapping depending on set:
        if leg in stance_set:
            # use (is_st) directly
            da, db, dc, F = leg_deltas(uu, is_stance=is_st)
        else:
            # swing_set: swap stance/swing meaning
            da, db, dc, F = leg_deltas(uu, is_stance=not is_st)

        ja = jm.get(f"{leg}{HIP}")
        jb = jm.get(f"{leg}{SWEEP}")
        jc = jm.get(f"{leg}{KNEE}")

        if ja is not None: set_pos(robot_id, ja, signs[leg]["hip"]   * (base_a + da), max(F, F_HOLD))
        if jb is not None: set_pos(robot_id, jb, signs[leg]["sweep"] * (base_b + db), max(F, F_HOLD))
        if jc is not None: set_pos(robot_id, jc, signs[leg]["knee"]  * (base_c + dc), max(F, F_HOLD))


# -------------------------
# Main
# -------------------------
def main():
    p.connect(p.GUI)
    p.setRealTimeSimulation(0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    p.resetSimulation()
    p.setGravity(0,0,GRAVITY)
    p.setPhysicsEngineParameter(
        fixedTimeStep=DT,
        numSolverIterations=260,
        enableConeFriction=1
    )

    plane = p.loadURDF("plane.urdf")
    p.changeDynamics(plane, -1, lateralFriction=PLANE_FRICTION)

    p.setAdditionalSearchPath(os.getcwd())
    flags = p.URDF_USE_SELF_COLLISION if USE_SELF_COLLISION else 0

    robot_id = p.loadURDF(
        URDF_PATH,
        basePosition=[0,0,SPAWN_Z],
        baseOrientation=p.getQuaternionFromEuler([0,0,0]),
        useFixedBase=False,
        flags=flags
    )

    # Increase friction + damping so it doesn't "explode"
    for link in range(-1, p.getNumJoints(robot_id)):
        p.changeDynamics(robot_id, link,
                         lateralFriction=ROBOT_FRICTION,
                         linearDamping=0.12,
                         angularDamping=0.14,
                         restitution=0.0)

    jm = build_joint_map(robot_id)

    legs = ["leg1","leg2","leg3","leg4"]

    # Calibrate signs + store foot link for each leg
    signs = {}
    foot_link_of_leg = {}
    neutral = {}
    for leg in legs:
        sgn, n, foot_link = calibrate_leg_signs(robot_id, jm, leg)
        signs[leg] = sgn
        neutral[leg] = n
        foot_link_of_leg[leg] = foot_link

    # Sliders
    sliders = make_sliders(legs)

    # Pre-fill sliders with a "strong stand guess" to avoid immediate collapse
    # (You will tune from here.)
    preset = {
        "a": +0.45,
        "b": -0.65,
        "c": +1.20
    }
    for leg in legs:
        p.addUserDebugText(f"Preset stand loaded; tune sliders then switch MODE=1 to walk.",
                           [0.0,0.0,1.1], [1,1,1], 1.0, 2.0)
        # Can't programmatically set slider values in PyBullet,
        # so just use the preset internally until you move the sliders.
    preset_used = True

    front = rear = None
    classified = False
    t0 = time.time()

    while True:
        t = time.time() - t0
        stand, mode, gait_hz = read_stand_from_sliders(sliders, legs)

        # If user hasn't moved sliders yet, keep applying a good preset so it stands
        if preset_used:
            for leg in legs:
                stand[leg]["a"] = preset["a"]
                stand[leg]["b"] = preset["b"]
                stand[leg]["c"] = preset["c"]

        # If sliders moved significantly, stop forcing preset
        # (detect by any slider deviating from 0 by a bit)
        if preset_used:
            moved = False
            for leg in legs:
                if abs(p.readUserDebugParameter(sliders[(leg,"a")])) > 0.02: moved = True
                if abs(p.readUserDebugParameter(sliders[(leg,"b")])) > 0.02: moved = True
                if abs(p.readUserDebugParameter(sliders[(leg,"c")])) > 0.02: moved = True
            if moved:
                preset_used = False

        if mode < 0.5:
            # CALIBRATE: apply stand pose only (strong force)
            apply_pose(robot_id, jm, signs, stand, F_STAND)
            classified = False
        else:
            # WALK: first ensure we are standing for a moment, then classify front/back from STAND pose
            apply_pose(robot_id, jm, signs, stand, F_STAND)

            if not classified:
                # settle for ~0.6s before classifying
                if t > 0.6:
                    front, rear, fl, fr, foot_pos = classify_front_back_from_pose(robot_id, jm, legs, foot_link_of_leg)
                    print("Front legs:", front, "Rear legs:", rear)
                    for L in legs:
                        fp = foot_pos[L]
                        print(f"{L} foot base: x={fp[0]:.3f}, y={fp[1]:.3f}, z={fp[2]:.3f}")
                    classified = True

            if classified:
                apply_walk(robot_id, jm, signs, stand, front, rear, t, gait_hz)

        p.stepSimulation()
        time.sleep(DT)

if __name__ == "__main__":
    main()
