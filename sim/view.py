"""Watch an episode in the MuJoCo viewer with the plume drawn as puffs.

    python view.py                         # learned policy, training plume
    python view.py --baseline              # hand-coded controller
    python view.py --plume filament --angle 45      # also: gusty, train
(on macOS run with `mjpython view.py`)
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from nosebot.baseline import DifferentialBaseline
from nosebot.env import CONTROL_DT, NoseBotEnv


def draw_plume(scn, env, z=0.14, max_geoms=400):
    """Add one translucent sphere per puff to a scene (viewer.user_scn or a Renderer scene)."""
    plume = env.plume
    c = plume.q / (2 * np.pi * plume.sigma ** 2)                  # centre concentration
    alpha = np.clip(c / (c.max() + 1e-9), 0.03, 1.0) * 0.35
    n0 = scn.ngeom
    for i in range(min(len(plume.age), max_geoms, scn.maxgeom - n0)):
        mujoco.mjv_initGeom(scn.geoms[n0 + i], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.5 * plume.sigma[i]),
                            np.array([plume.pos[i, 0], plume.pos[i, 1], z]),
                            np.eye(3).ravel(),
                            np.array([1.0, 0.5, 0.0, alpha[i]], np.float32))
    scn.ngeom = n0 + min(len(plume.age), max_geoms, scn.maxgeom - n0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="runs/policy_mem.zip")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--plume", default="puff", choices=["puff", "filament", "gusty", "train"])
    p.add_argument("--angle", type=float, default=None, help="fix the source angle [deg]")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = NoseBotEnv(plume=args.plume, fixed={} if args.angle is None else {"source_angle": args.angle})
    if args.baseline:
        ctrl = DifferentialBaseline()
    else:
        from stable_baselines3 import PPO
        ctrl = PPO.load(args.policy, device="cpu")

    obs, _ = env.reset(seed=args.seed)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = (0.3, 0, 0.1)
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 1.8, -60, 90
        while viewer.is_running():
            t0 = time.time()
            action, _ = ctrl.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            viewer.user_scn.ngeom = 0
            draw_plume(viewer.user_scn, env)
            viewer.sync()
            if term or trunc:
                print(f"episode end, error {info['error_deg']:+.1f} deg")
                args.seed += 1
                if hasattr(ctrl, "reset"):
                    ctrl.reset()
                obs, _ = env.reset(seed=args.seed)
            time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))
