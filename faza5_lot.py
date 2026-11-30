import glob
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from stable_baselines3 import PPO
from waypoint_env import WaypointAviary, START
from wizualizacja import Wizualizacja
from metryki import zageszczona_trasa, do_mapy, rozbij_blad

# Zadanie 5.1
SKALA = 0.02
LOOKAHEAD = 0.6
MARGINES_POZ = 10.0
MARGINES_PION = 10.0

parser = argparse.ArgumentParser()
parser.add_argument("plik", nargs="?", default=None)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--predkosc", type=float, default=1.0)
parser.add_argument("--bez_kamery", action="store_true")
parser.add_argument("--dystans", type=float, default=1.5)
args = parser.parse_args()
GUI = args.gui

if args.plik:
    PLIK = os.path.splitext(args.plik)[0] + ".npy"
else:
    PLIK = max(glob.glob("trasy/trasa_*.npy"), key=os.path.getmtime)
print("trasa:", PLIK)
WYNIK = os.path.join(os.path.dirname(PLIK), os.path.basename(PLIK).replace("trasa", "lot", 1))
trasa = np.load(PLIK)

teren = None
INFO = PLIK.replace(".npy", "_info.npz")
if os.path.exists(INFO):
    info = np.load(INFO)
    teren = info["teren"]
    MARGINES_POZ = float(info["margines_poz"])
    MARGINES_PION = float(info["d_min"])
print("marginesy: poziomo %.0f m, pionowo %.0f m" % (MARGINES_POZ, MARGINES_PION))

ref = zageszczona_trasa(trasa, SKALA, START)
print("dlugosc trasy: %.0f m (w symulacji %.1f m)" % (len(ref) * 0.05 / SKALA, len(ref) * 0.05))

# Zadanie 5.2
model = PPO.load("model/best_model", device="cpu")
env = WaypointAviary(gui=GUI, losuj_cel=False)
env.ustaw_cel(ref[0])
obs, _ = env.reset()
if GUI:
    wiz = Wizualizacja(env, ref, predkosc=args.predkosc, kamera=not args.bez_kamery,
                       odleglosc=args.dystans)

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
    if GUI:
        wiz.krok(p, krok, np.min(np.linalg.norm(okno - p, axis=1)) / SKALA)
    if cel == len(ref) - 1 and np.linalg.norm(p - ref[-1]) < 0.1:
        break
    if p[2] < 0.05:
        print("dron spadl")
        break
if GUI:
    input("Lot zakonczony - nacisnij Enter, aby zamknac okno symulacji...")
env.close()

# Zadanie 5.3
lot = np.array(lot)
np.save(WYNIK, lot)
ref_m = do_mapy(ref, trasa, SKALA, START)
lot_m = do_mapy(lot, trasa, SKALA, START)
s, e_xy, dz = rozbij_blad(ref_m, lot_m)
e_3d = np.sqrt(e_xy ** 2 + dz ** 2)
opadniecie = max(0.0, -dz.min())
bezpieczny = e_xy.max() < MARGINES_POZ and opadniecie < MARGINES_PION

print()
print("czas lotu: %.1f s" % (len(lot) / 30))
print("WYNIKI W SKALI MAPY [m]:")
print("  blad 3D        sredni %5.1f   max %5.1f" % (e_3d.mean(), e_3d.max()))
print("  blad poziomy   sredni %5.1f   max %5.1f   (margines %.0f)" % (e_xy.mean(), e_xy.max(), MARGINES_POZ))
print("  max opadniecie ponizej trasy  %5.1f   (margines %.0f)" % (opadniecie, MARGINES_PION))
print("  LOT", "BEZPIECZNY" if bezpieczny else "NIEBEZPIECZNY")

# Zadanie 5.4
s_ref = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(trasa[:, :2], axis=0), axis=1))])
fig, ax = plt.subplots(2, 2, figsize=(16, 10))

a = ax[0, 0]
a.plot(trasa[:, 0], trasa[:, 1], "k--", lw=1, label="trasa A*")
odcinki = np.stack([lot_m[:-1, :2], lot_m[1:, :2]], axis=1)
linia = LineCollection(odcinki, cmap="RdYlGn_r", norm=plt.Normalize(0, MARGINES_POZ), lw=3)
linia.set_array(e_xy[:-1])
a.add_collection(linia)
plt.colorbar(linia, ax=a, label="blad poziomy [m]")
a.plot(trasa[0, 0], trasa[0, 1], "bo", ms=8, label="start")
a.plot(trasa[-1, 0], trasa[-1, 1], "m*", ms=14, label="cel")
a.set_aspect("equal", adjustable="datalim")
a.tick_params(axis="x", rotation=30)
a.set_xlabel("wschod [m, EPSG:2180]")
a.set_ylabel("polnoc [m]")
a.set_title("Widok z gory - kolor = blad poziomy")
a.legend(loc="best", fontsize=8)

a = ax[0, 1]
if teren is not None:
    a.fill_between(s_ref, np.min(teren) - 5, teren, color="gray", alpha=0.6, label="teren + obiekty")
a.plot(s_ref, trasa[:, 2], "k--", lw=1.5, label="trasa A*")
a.plot(s, lot_m[:, 2], "r-", lw=1.5, label="lot PPO")
a.set_xlabel("droga [m]")
a.set_ylabel("wysokosc [m n.p.m.]")
a.set_title("Profil lotu")
a.legend()

a = ax[1, 0]
a.plot(s, e_xy, "b-")
a.axhline(MARGINES_POZ, color="r", ls="--", label="margines %.0f m" % MARGINES_POZ)
a.set_xlabel("droga [m]")
a.set_ylabel("odchylenie poziome [m]")
a.set_title("Blad poziomy: max %.1f m" % e_xy.max())
a.set_ylim(0, max(MARGINES_POZ, e_xy.max()) * 1.15)
a.legend()

a = ax[1, 1]
a.plot(s, dz, "b-")
a.axhline(0, color="k", lw=0.5)
a.axhline(-MARGINES_PION, color="r", ls="--", label="margines -%.0f m" % MARGINES_PION)
a.set_xlabel("droga [m]")
a.set_ylabel("dron - trasa [m]  (ujemne = ponizej)")
a.set_title("Odchylenie pionowe: max opadniecie %.1f m" % opadniecie)
a.legend()

fig.suptitle("%s  |  lot %s" % (os.path.basename(PLIK), "BEZPIECZNY" if bezpieczny else "NIEBEZPIECZNY"))
plt.tight_layout()
plt.savefig(WYNIK.replace(".npy", ".png"), dpi=100)
plt.show()
