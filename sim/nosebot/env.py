"""Gymnasium environment: NOSE-BOT pan head tracking an odour source.

Observation (73 values, float32)
    [ 0:24]  left  sensor history, oldest -> newest, one sample every 0.5 s
    [24:48]  right sensor history
    [48:72]  head angle history (angle / ANGLE_LIMIT), same instants
    [72]     previous action
Action (1 value in [-1, 1])
    change of servo target this step, scaled by MAX_STEP (5 deg per 0.1 s)
Reward
    -|bearing error| (scaled) + bonus inside 10 deg - small action penalty
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .plume import FilamentPlume, PuffPlume
from .sensor import MQ2Pair, inhale

CONTROL_DT = 0.1                    # 10 Hz, same as the planned firmware loop
ANGLE_LIMIT = np.deg2rad(95.0)
MAX_STEP = np.deg2rad(5.0)
HIST_LEN, HIST_STRIDE = 24, 5       # 24 samples, 0.5 s apart = 12 s window
OBS_DIM = 3 * HIST_LEN + 1
XML = Path(__file__).with_name("head.xml")

# Randomisation ranges (uniform unless noted). Placeholder values: tighten
# them around measured numbers once the real sensors have been characterised.
RANGES = dict(
    source_angle=(-75.0, 75.0),      # deg, bearing of source from the head
    source_dist=(0.35, 0.9),         # m
    start_angle=(-60.0, 60.0),       # deg
    wind_speed=(0.04, 0.15),         # m/s
    wind_offset=(-15.0, 15.0),       # deg off the source->head line (sets the accuracy floor)
    diffusivity=(1e-3, 4e-3),        # m^2/s
    turb_vel=(0.01, 0.03),           # m/s
    strength=(0.4, 2.5),             # log-uniform, relative release rate
    tau_rise=(2.0, 10.0),            # s
    tau_fall=(10.0, 60.0),           # s
    gain=(0.95, 1.05),               # per sensor, log-uniform (assumes the two sensors are calibrated)
    noise=(0.01, 0.04),
    drift_rate=(0.0, 0.004),
    nostril_splay=(20.0, 45.0),      # deg each nostril points outwards
    inlet_sharpness=(0.7, 2.0),
    servo_kp_scale=(0.5, 2.0),
    # 'train' plume only: unsteady wind and intermittent release
    meander_std=(0.0, 0.35),         # rad, wander of the wind direction
    meander_tau=(3.0, 10.0),         # s
    burst_on=(0.8, 4.0),             # s, mean time the source is releasing
    burst_off=(0.0, 2.0),            # s, mean gap (below 0.1 = continuous)
)
STRENGTH_SCALE = 0.05                # brings typical readings to order 1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class NoseBotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, plume="train", episode_seconds=40.0, preroll_seconds=25.0, fixed=None):
        """plume: 'train'    puffs with randomised meander and bursts (used for training)
                  'puff'     steady wind, continuous release (the easy case)
                  'filament' thin meandering bursty filaments
                  'gusty'    filaments with stronger meander and long gaps (hardest)
        fixed: dict of parameter -> value to pin instead of randomising,
               e.g. {'source_angle': 30.0} for evaluation."""
        self.plume_kind = plume
        self.max_steps = int(episode_seconds / CONTROL_DT)
        self.preroll_steps = int(preroll_seconds / CONTROL_DT)
        self.fixed = dict(fixed or {})

        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(CONTROL_DT / self.model.opt.timestep))
        self._kp0 = self.model.actuator_gainprm[0, 0]
        self._site = [self.model.site(n).id for n in ("nostril_L", "nostril_R")]
        self._pivot = None

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    # ------------------------------------------------------------------ helpers
    def _draw(self, name, log=False):
        if name in self.fixed:
            return self.fixed[name]
        lo, hi = RANGES[name]
        if log:
            return float(np.exp(self.np_random.uniform(np.log(lo), np.log(hi))))
        return float(self.np_random.uniform(lo, hi))

    @property
    def head_angle(self):
        return float(self.data.qpos[0])

    def _sense(self):
        xy = self.data.site_xpos[self._site][:, :2]
        dirs = self.head_angle + np.array([self.splay, -self.splay])
        conc = inhale(self.plume, xy, dirs, self.sharpness)
        return self.sensors.step(conc, CONTROL_DT)

    def _push_history(self, reading):
        self._hist = np.roll(self._hist, -1, axis=0)
        self._hist[-1] = (reading[0], reading[1], self.head_angle / ANGLE_LIMIT)

    def _obs(self):
        h = self._hist[::-1][::HIST_STRIDE][:HIST_LEN][::-1]     # newest is last
        return np.concatenate([h[:, 0], h[:, 1], h[:, 2], [self._prev_action]]).astype(np.float32)

    def error(self):
        """Signed bearing error [rad]: positive = source is to the left."""
        return float(wrap(self.source_bearing - self.head_angle))

    # ---------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)

        start = np.deg2rad(self._draw("start_angle"))
        self.data.qpos[0] = start
        self.target = start
        self.data.ctrl[0] = start
        self.model.actuator_gainprm[0, 0] = self._kp0 * self._draw("servo_kp_scale", log=True)
        self.model.actuator_biasprm[0, 1] = -self.model.actuator_gainprm[0, 0]
        mujoco.mj_forward(self.model, self.data)

        pivot = self.data.body("head").xpos[:2].copy()
        self.source_bearing = np.deg2rad(self._draw("source_angle"))
        dist = self._draw("source_dist")
        self.source_xy = pivot + dist * np.array([np.cos(self.source_bearing), np.sin(self.source_bearing)])
        self.data.mocap_pos[0, :2] = self.source_xy
        mujoco.mj_forward(self.model, self.data)             # place the source marker

        thin = self.plume_kind in ("filament", "gusty")
        cls = FilamentPlume if thin else PuffPlume
        kw = dict(wind_speed=self._draw("wind_speed"),
                  wind_offset=np.deg2rad(self._draw("wind_offset")),
                  strength=STRENGTH_SCALE * self._draw("strength", log=True))
        if not thin:
            kw.update(diffusivity=self._draw("diffusivity", log=True), turb_vel=self._draw("turb_vel"))
        if self.plume_kind == "train":
            kw.update(meander_std=self._draw("meander_std"), meander_tau=self._draw("meander_tau"))
            on, off = self._draw("burst_on"), self._draw("burst_off")
            if off >= 0.1:
                kw.update(burst_on=on, burst_off=off)
        elif self.plume_kind == "gusty":
            kw.update(meander_std=0.5, burst_on=1.0, burst_off=2.0)
        self.plume = cls(rng, self.source_xy, pivot, **kw)

        self.sensors = MQ2Pair(rng, tau_rise=self._draw("tau_rise", log=True),
                               tau_fall=self._draw("tau_fall", log=True),
                               gain=(self._draw("gain", log=True), self._draw("gain", log=True)),
                               noise=self._draw("noise"), drift_rate=self._draw("drift_rate"))
        self.splay = np.deg2rad(self._draw("nostril_splay"))
        self.sharpness = self._draw("inlet_sharpness")

        self._hist = np.zeros((HIST_LEN * HIST_STRIDE, 3))
        self._hist[:, 2] = start / ANGLE_LIMIT
        self._prev_action = 0.0
        self._t = 0
        # let the plume reach the head and the sensors warm up, head held still
        for _ in range(self.preroll_steps):
            self.plume.step(CONTROL_DT)
            self._push_history(self._sense())
        return self._obs(), {"error_deg": np.rad2deg(self.error())}

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        self.target = float(np.clip(self.target + a * MAX_STEP, -ANGLE_LIMIT, ANGLE_LIMIT))
        self.data.ctrl[0] = self.target
        mujoco.mj_step(self.model, self.data, self.n_sub)
        self.plume.step(CONTROL_DT)
        self._push_history(self._sense())
        self._prev_action = a
        self._t += 1

        err = abs(self.error())
        reward = -err / (np.pi / 2) + (0.5 if err < np.deg2rad(10) else 0.0) - 0.02 * a * a
        return self._obs(), reward, False, self._t >= self.max_steps, {"error_deg": np.rad2deg(self.error())}
