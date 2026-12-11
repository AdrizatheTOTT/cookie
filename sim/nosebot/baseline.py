"""Hand-coded reference controller: turn toward the stronger nostril."""
import numpy as np

from .env import HIST_LEN


class DifferentialBaseline:
    def __init__(self, gain=0.1, floor=0.03):
        self.gain, self.floor = gain, floor
        self.reset()

    def reset(self):
        self._sweep = 1.0

    def predict(self, obs, **_):
        left, right = obs[HIST_LEN - 1], obs[2 * HIST_LEN - 1]
        angle = obs[3 * HIST_LEN - 1]              # normalised to [-1, 1]
        total = left + right
        if total < self.floor:                      # smelling nothing: sweep slowly
            if abs(angle) > 0.9:
                self._sweep = -np.sign(angle)
            return np.array([0.4 * self._sweep], np.float32), None
        return np.array([np.clip(self.gain * (left - right) / total, -1, 1)], np.float32), None
