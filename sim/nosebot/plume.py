"""2-D odour plume models (plan view, at nostril height).

All plumes are sums of Gaussian puffs released at the source and carried
by the wind. They are cheap stand-ins for real turbulent dispersion, not CFD.

PuffPlume      - smooth-ish puffs. Steady by default; optional wind-direction
                 meander and bursty (on/off) release.
FilamentPlume  - test plume: thin filaments, strong meander, bursty release.
"""
import numpy as np


class PuffPlume:
    def __init__(self, rng, source_xy, target_xy, *, wind_speed=0.08, wind_offset=0.0,
                 diffusivity=2e-3, turb_vel=0.02, emit_rate=5.0, strength=1.0,
                 sigma0=0.02, lifetime=30.0, meander_std=0.0, meander_tau=6.0,
                 burst_on=None, burst_off=None):
        self.rng = rng
        self.source = np.asarray(source_xy, float)
        to_target = np.asarray(target_xy, float) - self.source
        self.base_dir = np.arctan2(to_target[1], to_target[0]) + wind_offset
        self.wind_speed = wind_speed
        self.D = diffusivity
        self.turb_vel = turb_vel
        self.turb_tau = 2.0
        self.emit_rate = emit_rate
        self.q = strength / emit_rate          # mass per puff: release rate is independent of emit_rate
        self.sigma0 = sigma0
        self.lifetime = lifetime
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))            # per-puff turbulent velocity
        self.age = np.zeros(0)
        self.wind = np.zeros(2)                # current mean wind vector
        self._emit_acc = 0.0
        self.meander_std, self.meander_tau = meander_std, meander_tau
        self.burst_on, self.burst_off = burst_on, burst_off      # mean on/off durations [s], None = continuous
        self._meander = meander_std * rng.standard_normal() if meander_std > 0 else 0.0
        self._on = True

    def _wind_dir(self, dt):
        if self.meander_std > 0:                # slow random wander of the wind direction
            a = dt / self.meander_tau
            self._meander += -a * self._meander + self.meander_std * np.sqrt(2 * a) * self.rng.standard_normal()
        return self.base_dir + self._meander

    def _emitting(self, dt):
        if self.burst_on is None or self.burst_off is None:
            return True
        mean = self.burst_on if self._on else self.burst_off
        if self.rng.random() < dt / mean:
            self._on = not self._on
        return self._on

    def step(self, dt):
        d = self._wind_dir(dt)
        wind = self.wind = self.wind_speed * np.array([np.cos(d), np.sin(d)])
        n = len(self.age)
        if n:
            a = dt / self.turb_tau
            self.vel += -a * self.vel + self.turb_vel * np.sqrt(2 * a) * self.rng.standard_normal((n, 2))
            self.pos += (wind + self.vel) * dt
            self.age += dt
            keep = self.age < self.lifetime
            self.pos, self.vel, self.age = self.pos[keep], self.vel[keep], self.age[keep]
        if self._emitting(dt):
            self._emit_acc += self.emit_rate * dt
        k = int(self._emit_acc)
        if k:
            self._emit_acc -= k
            self.pos = np.vstack([self.pos, np.tile(self.source, (k, 1))])
            self.vel = np.vstack([self.vel, self.turb_vel * self.rng.standard_normal((k, 2))])
            self.age = np.concatenate([self.age, np.zeros(k)])

    @property
    def sigma(self):
        return np.sqrt(self.sigma0 ** 2 + 2 * self.D * self.age)

    @property
    def arrival_dir(self):
        """Direction each puff is coming FROM (upwind of its own motion) [rad]."""
        v = self.wind + self.vel
        return np.arctan2(-v[:, 1], -v[:, 0])

    def contributions(self, pts):
        """Concentration each puff adds at each point. pts (m,2) -> (m, n_puffs)."""
        if len(self.age) == 0:
            return np.zeros((len(pts), 0))
        s2 = self.sigma ** 2
        d2 = ((pts[:, None, :] - self.pos[None, :, :]) ** 2).sum(-1)
        return self.q / (2 * np.pi * s2) * np.exp(-d2 / (2 * s2))


class FilamentPlume(PuffPlume):
    def __init__(self, rng, source_xy, target_xy, **kw):
        kw.setdefault("diffusivity", 6e-4)
        kw.setdefault("turb_vel", 0.035)
        kw.setdefault("emit_rate", 10.0)
        kw.setdefault("sigma0", 0.01)
        kw.setdefault("meander_std", 0.35)
        kw.setdefault("meander_tau", 6.0)
        kw.setdefault("burst_on", 1.5)
        kw.setdefault("burst_off", 1.0)
        super().__init__(rng, source_xy, target_xy, **kw)
