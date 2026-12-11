"""Nostril inlet + MQ2-style gas sensor models.

All numbers here are PLACEHOLDERS until the real sensors are characterised
(step-response test). The environment randomises them widely on purpose.
"""
import numpy as np


def inhale(plume, site_xy, site_dir, sharpness=1.0):
    """Concentration reaching each nostril.

    Each nostril is a directional inlet (cardioid) aimed along site_dir.
    Odour arrives with the air that carries it, so a puff counts fully when
    the nostril faces into that puff's motion (faces upwind) and is blocked
    by the head/septum when it comes from behind. What the head can find is
    therefore the direction the odour arrives from, i.e. upwind.
    This inlet directivity is the main assumption to verify on the printed head.

    site_xy (2,2) world positions, site_dir (2,) world headings [rad].
    """
    c = plume.contributions(site_xy)                       # (2, n)
    if c.shape[1] == 0:
        return np.zeros(2)
    w = (0.5 * (1 + np.cos(plume.arrival_dir[None, :] - site_dir[:, None]))) ** sharpness
    return (c * w).sum(1)


class MQ2Pair:
    """Two slow metal-oxide sensors: saturation -> asymmetric first-order lag
    -> gain mismatch + baseline drift + noise. Output is 'baseline-subtracted
    reading', the same quantity the ESP32 firmware should stream."""

    def __init__(self, rng, tau_rise=5.0, tau_fall=25.0, gain=(1.0, 1.0),
                 noise=0.02, drift_rate=0.002, saturation=4.0):
        self.rng = rng
        self.tau_rise, self.tau_fall = tau_rise, tau_fall
        self.gain = np.asarray(gain, float)
        self.noise, self.drift_rate, self.sat = noise, drift_rate, saturation
        self.y = np.zeros(2)
        self.drift = np.zeros(2)

    def step(self, conc, dt):
        x = conc / (1 + conc / self.sat)
        tau = np.where(x > self.y, self.tau_rise, self.tau_fall)
        self.y += (x - self.y) * (1 - np.exp(-dt / tau))
        self.drift += self.drift_rate * np.sqrt(dt) * self.rng.standard_normal(2)
        return self.gain * self.y + self.drift + self.noise * self.rng.standard_normal(2)
