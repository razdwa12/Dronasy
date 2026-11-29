import numpy as np
from gymnasium import spaces
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

START = np.array([0.0, 0.0, 1.0])


class WaypointAviary(BaseRLAviary):

    def __init__(self, gui=False, act=ActionType.RPM, losuj_cel=True):
        self.EPISODE_LEN_SEC = 8
        self.losuj_cel = losuj_cel
        self.cel = START.copy()
        self.rng = np.random.default_rng()
        super().__init__(drone_model=DroneModel.CF2X,
                         num_drones=1,
                         initial_xyzs=START.reshape(1, 3),
                         physics=Physics.PYB,
                         pyb_freq=240,
                         ctrl_freq=30,
                         gui=gui,
                         obs=ObservationType.KIN,
                         act=act)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.losuj_cel:
            self.cel = START + self.rng.uniform([-1, -1, -0.5], [1, 1, 0.5])
        return super().reset(seed=seed, options=options)

    def ustaw_cel(self, cel):
        self.cel = np.array(cel, dtype=float)

    def _observationSpace(self):
        s = super()._observationSpace()
        low = s.low.copy()
        low[:, 2] = -np.inf
        return spaces.Box(low=low, high=s.high, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        obs[0, 0:3] = obs[0, 0:3] - self.cel
        return obs

    def _rozbity(self, s):
        return (np.linalg.norm(s[0:3] - self.cel) > 2.5 or s[2] < 0.05
                or abs(s[7]) > 0.8 or abs(s[8]) > 0.8)

    def _computeReward(self):
        s = self._getDroneStateVector(0)
        if self._rozbity(s):
            return -10.0
        e = np.linalg.norm(s[0:3] - self.cel)
        return np.exp(-2 * e) - 0.02 * np.linalg.norm(s[13:16])

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        s = self._getDroneStateVector(0)
        if self._rozbity(s):
            return True
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self):
        s = self._getDroneStateVector(0)
        return {"blad": float(np.linalg.norm(s[0:3] - self.cel))}
