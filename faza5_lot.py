import sys
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from waypoint_env import WaypointAviary, START

# Zadanie 5.1
SKALA = 0.02
LOOKAHEAD = 0.6
GUI = "--gui" in sys.argv

PLIK = [a for a in sys.argv[1:] if a.endswith(".npy")]
if PLIK:
    PLIK = PLIK[0]
else:
    PLIK = max(glob.glob("trasy/trasa_*.npy"), key=os.path.getmtime)
print("trasa:", PLIK)
WYNIK = os.path.join(os.path.dirname(PLIK), os.path.basename(PLIK).replace("trasa", "lot", 1))
trasa = np.load(PLIK)
ref = (trasa - trasa[0]) * SKALA + START

s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))])
s_gesto = np.arange(0, s[-1], 0.05)
ref = np.column_stack([np.interp(s_gesto, s, ref[:, k]) for k in range(3)])
print("dlugosc trasy w symulacji [m]:", round(s[-1], 2))

# Zadanie 5.2
model = PPO.load("model/best_model", device="cpu")
env = WaypointAviary(gui=GUI, losuj_cel=False)
env.ustaw_cel(ref[0])
obs, _ = env.reset()

lot = []
indeks = 0
for krok in range(30 * 180):
    p = env._getDroneStateVector(0)[0:3]
    lot.append(p.copy())
    okno = ref[indeks:indeks + 200]
    indeks += int(np.argmin(np.linalg.norm(okno - p, axis=1)))
    cel = min(indeks + int(LOOKAHEAD / 0.05), len(ref) - 1)
    env.ustaw_cel(ref[cel])
    obs = env._computeObs()
    akcja, _ = model.predict(obs, deterministic=True)
    obs, r, _, _, info = env.step(akcja)
    if cel == len(ref) - 1 and np.linalg.norm(p - ref[-1]) < 0.1:
        break
    if p[2] < 0.05:
        print("dron spadl")
        break
env.close()

# Zadanie 5.3
lot = np.array(lot)
bledy = np.array([np.min(np.linalg.norm(ref - p, axis=1)) for p in lot])
print("czas lotu [s]:", round(len(lot) / 30, 1))
print("blad sredni [m]:", round(bledy.mean(), 3), "max [m]:", round(bledy.max(), 3))
print("blad w skali mapy: sredni", round(bledy.mean() / SKALA, 1), "m, max", round(bledy.max() / SKALA, 1), "m")
np.save(WYNIK, lot)

# Zadanie 5.4
fig = plt.figure(figsize=(16, 6))
ax = fig.add_subplot(1, 3, 1, projection="3d")
ax.plot(*ref.T, "k--", label="trasa A*")
ax.plot(*lot.T, "r-", label="lot PPO")
ax.set_title("Lot 3D")
ax.legend()
ax = fig.add_subplot(1, 3, 2)
ax.plot(ref[:, 0], ref[:, 1], "k--")
ax.plot(lot[:, 0], lot[:, 1], "r-")
ax.set_aspect("equal")
ax.set_title("Widok z gory [m]")
ax = fig.add_subplot(1, 3, 3)
ax.plot(np.arange(len(bledy)) / 30, bledy)
ax.set_xlabel("czas [s]")
ax.set_ylabel("odchylenie od trasy [m]")
ax.set_title("Blad sledzenia")
plt.tight_layout()
plt.savefig(WYNIK.replace(".npy", ".png"), dpi=100)
plt.show()
