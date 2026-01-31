import random
import numpy as np
import cv2
import pybullet as p
import pybullet_data

def d2m(z, n, f):
    z = np.clip(z, 1e-6, 1.0 - 1e-6)
    return (f * n) / (f - (f - n) * z)

def cam_mats(rid, w, h, fov, n, f, off, ahead):
    pos, orn = p.getBasePositionAndOrientation(rid)
    pos = np.array(pos, np.float32)
    rot = np.array(p.getMatrixFromQuaternion(orn), np.float32).reshape(3, 3)
    fw, up = rot[:, 0], rot[:, 2]
    eye = pos + rot @ off
    tgt = eye + fw * ahead
    view = p.computeViewMatrix(eye.tolist(), tgt.tolist(), up.tolist())
    proj = p.computeProjectionMatrixFOV(fov=fov, aspect=float(w)/float(h), nearVal=n, farVal=f)
    return view, proj

def render(view, proj, w, h, n, f):
    img = p.getCameraImage(w, h, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    rgba = np.array(img[2], np.uint8).reshape(h, w, 4)
    rgb = rgba[:, :, :3]
    dep = d2m(np.array(img[3], np.float32).reshape(h, w), n, f)
    seg = np.array(img[4], np.int32).reshape(h, w)
    return rgb, dep, seg

def px2w(u, v, depm, view, proj, w, h, n, f):
    x = (2.0 * u / (w - 1)) - 1.0
    y = 1.0 - (2.0 * v / (h - 1))
    db = (f * n / max(depm, 1e-6) - f) / (n - f)
    db = float(np.clip(db, 1e-6, 1.0 - 1e-6))
    z = 2.0 * db - 1.0
    V = np.array(view, np.float32).reshape(4, 4).T
    P = np.array(proj, np.float32).reshape(4, 4).T
    inv = np.linalg.inv(P @ V)
    q = inv @ np.array([x, y, z, 1.0], np.float32)
    q /= max(q[3], 1e-6)
    return q[:3].tolist()

def ground(bid, lift=0.003):
    mn, _ = p.getAABB(bid, -1)
    pos, orn = p.getBasePositionAndOrientation(bid)
    p.resetBasePositionAndOrientation(bid, [pos[0], pos[1], pos[2] + (0.0 - mn[2]) + lift], orn)

def pose_victim(bid):
    pos, _ = p.getBasePositionAndOrientation(bid)
    yaw = random.uniform(-np.pi, np.pi)
    if random.random() < 0.5:
        roll = random.choice([-1.55, 1.55]) + random.uniform(-0.15, 0.15)
        pitch = random.uniform(-0.25, 0.25)
    else:
        pitch = random.choice([-1.55, 1.55]) + random.uniform(-0.15, 0.15)
        roll = random.uniform(-0.25, 0.25)
    p.resetBasePositionAndOrientation(bid, pos, p.getQuaternionFromEuler([roll, pitch, yaw]))
    ground(bid, 0.002)

def spawn_humans(c, sp, scale):
    ids = []
    for _ in range(c):
        x = 1.2 + random.uniform(-sp[0], sp[0])
        y = 0.0 + random.uniform(-sp[1], sp[1])
        yaw = random.uniform(-np.pi, np.pi)
        hid = p.loadURDF("humanoid/humanoid.urdf", [x, y, 1.2], p.getQuaternionFromEuler([0, 0, yaw]),
                         useFixedBase=True, globalScaling=scale)
        ids.append(hid)
        ground(hid, 0.003)
        if random.random() < 0.9:
            pose_victim(hid)
    return ids

def spawn_fire(c, sp):
    ids = []
    for _ in range(c):
        x = 1.8 + random.uniform(-sp[0]*0.6, sp[0]*0.6)
        y = 0.0 + random.uniform(-sp[1]*0.6, sp[1]*0.6)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.08])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.08], rgbaColor=[1, 0.35, 0.0, 1])
        ids.append(p.createMultiBody(0.0, col, vis, [x, y, 0.09]))
    return ids

def spawn_rubble(n, sp):
    ids = []
    for _ in range(n):
        half = [random.uniform(0.03, 0.07), random.uniform(0.02, 0.06), random.uniform(0.02, 0.06)]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=[0.55 + random.uniform(-0.1, 0.1),
                                             0.55 + random.uniform(-0.1, 0.1),
                                             0.55 + random.uniform(-0.1, 0.1), 1.0])
        x = 1.45 + random.uniform(-0.35, 0.35)
        y = 0.0 + random.uniform(-0.55, 0.55)
        z = 1.5 + random.uniform(0.0, 0.5)
        ids.append(p.createMultiBody(0.15, col, vis, [x, y, z],
                                     p.getQuaternionFromEuler([random.uniform(-3, 3),
                                                               random.uniform(-3, 3),
                                                               random.uniform(-3, 3)])))
    return ids

def obj_ids(seg):
    return seg & ((1 << 24) - 1)

def boxes_for(seg, bids):
    o = obj_ids(seg)
    out = []
    for bid in bids:
        ys, xs = np.where(o == bid)
        if xs.size < 30:
            continue
        out.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    return out

def union_box(seg, bids):
    if not bids:
        return None
    o = obj_ids(seg)
    m = np.isin(o, np.array(bids, np.int32))
    ys, xs = np.where(m)
    if xs.size < 60:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

def draw2d(bgr, dets, k=4):
    dets = sorted(dets, key=lambda d: d["c"], reverse=True)[:k]
    for d in dets:
        x1, y1, x2, y2 = d["b"]
        pct = int(round(d["c"] * 100))
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(bgr, f'{d["n"].upper()} {pct}%', (x1, max(0, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return bgr

def label3d(dets, dep, view, proj, w, h, n, f, k=4):
    dets = sorted(dets, key=lambda d: d["c"], reverse=True)[:k]
    for d in dets:
        x1, y1, x2, y2 = d["b"]
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        cx, cy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
        z = float(dep[cy, cx])
        if not np.isfinite(z) or z < n or z > f:
            continue
        wxyz = px2w(cx, cy, z, view, proj, w, h, n, f)
        wxyz[2] += 0.08
        pct = int(round(d["c"] * 100))
        p.addUserDebugText(f'{d["n"].upper()} {pct}%', wxyz, [1, 0, 0], 0.7, 0.12)

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetDebugVisualizerCamera(1.45, 35, -25, [0, 0, 0.25])
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 240)
    p.loadURDF("plane.urdf")
    rid = p.loadURDF("robot.urdf", [0, 0, 0.25], p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=False)

    humans = spawn_humans(1, (1.0, 0.9), 0.34)
    fires = spawn_fire(1, (1.0, 0.9))
    rubble = spawn_rubble(70, (1.0, 0.9))

    for _ in range(240):
        p.stepSimulation()

    cv2.namedWindow("Robot Camera", cv2.WINDOW_NORMAL)

    while True:
        p.stepSimulation()
        view, proj = cam_mats(rid, 416, 416, 85, 0.02, 10.0, np.array([0.22, 0.0, 0.16], np.float32), 1.0)
        rgb, dep, seg = render(view, proj, 416, 416, 0.02, 10.0)

        dets = []
        for x1, y1, x2, y2 in boxes_for(seg, humans):
            dets.append({"n": "person", "c": 1.0, "b": (x1, y1, x2, y2)})
        for x1, y1, x2, y2 in boxes_for(seg, fires):
            dets.append({"n": "fire", "c": 1.0, "b": (x1, y1, x2, y2)})
        ub = union_box(seg, rubble)
        if ub is not None:
            dets.append({"n": "rubble", "c": 1.0, "b": ub})

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr = draw2d(bgr, dets, 4)
        cv2.imshow("Robot Camera", bgr)
        label3d(dets, dep, view, proj, 416, 416, 0.02, 10.0, 4)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cv2.destroyAllWindows()
    p.disconnect()

if __name__ == "__main__":
    main()
