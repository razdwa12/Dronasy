import os
import csv
import argparse
import warnings
import heapq
from datetime import datetime
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from mapa import wczytaj_mape
from waypoint_env import WaypointAviary, START
from wizualizacja import Wizualizacja
from metryki import zageszczona_trasa, do_mapy, rozbij_blad

warnings.filterwarnings("ignore")

# Zadanie 7.0
MAPY = ["data/PP_srodka.asc", "data/Poznan_glowny.asc"]
N_TRAS = 20
PRZESZKODY = 0
SEED = 0
MIN_ODLEGLOSC = 500.0
MAX_ODLEGLOSC = 1200.0

CELL = 5
D_MIN = 10.0
Z_AGL_MAX = 60.0
MARGIN = 2
LAMBDA = 5.0
MU = 1.0
PRZESZKODA_R = (10.0, 40.0)
PRZESZKODA_H = (30.0, 80.0)

SKALA = 0.02
LOOKAHEAD = 0.6
MARGINES_POZ = MARGIN * CELL
MARGINES_PION = D_MIN

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=N_TRAS)
parser.add_argument("--przeszkody", type=int, default=PRZESZKODY)
parser.add_argument("--seed", type=int, default=SEED)
parser.add_argument("--mapy", nargs="+", default=MAPY)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--d_min", type=float, default=D_MIN)
parser.add_argument("--predkosc", type=float, default=3.0)
args = parser.parse_args()
D_MIN = args.d_min
MARGINES_PION = D_MIN
rng = np.random.default_rng(args.seed)


# Zadanie 7.1
class Planer:
    def __init__(self, sciezka):
        self.nazwa = os.path.splitext(os.path.basename(sciezka))[0]
        self.grunt, self.pow_bazowa, self.X0, self.Y0 = wczytaj_mape(sciezka, None, CELL)
        self.r, self.c = self.grunt.shape
        self.brak = np.isnan(self.grunt) | np.isnan(self.pow_bazowa)
        xs = self.X0 + (np.arange(self.c) + 0.5) * CELL
        ys = self.Y0 + self.r * CELL - (np.arange(self.r) + 0.5) * CELL
        self.XX, self.YY = np.meshgrid(xs, ys)
        self.ustaw_powierzchnie(self.pow_bazowa.copy())

    def ustaw_powierzchnie(self, pow_):
        self.pow = pow_
        pow0 = np.where(self.brak, 0, pow_).astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN + 1, 2 * MARGIN + 1))
        self.z_lot = cv2.dilate(pow0, kernel) + D_MIN
        zakaz = self.brak | (self.z_lot - np.nan_to_num(self.grunt) > Z_AGL_MAX)
        self.zakaz = cv2.dilate(zakaz.astype(np.uint8), kernel).astype(bool)

    def do_metrow(self, i, j):
        return self.X0 + (j + 0.5) * CELL, self.Y0 + self.r * CELL - (i + 0.5) * CELL

    def losuj_punkty(self):
        wolne = np.argwhere(~self.zakaz)
        while True:
            a, b = wolne[rng.integers(len(wolne), size=2)]
            d = CELL * np.hypot(*(a - b))
            if MIN_ODLEGLOSC <= d <= MAX_ODLEGLOSC:
                return tuple(a), tuple(b)

    def astar(self, start, cel):
        ruchy = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        g = {start: 0.0}
        skad = {}
        kolejka = [(0.0, start)]
        while kolejka:
            _, a = heapq.heappop(kolejka)
            if a == cel:
                break
            for di, dj in ruchy:
                b = (a[0] + di, a[1] + dj)
                if not (0 <= b[0] < self.r and 0 <= b[1] < self.c) or self.zakaz[b]:
                    continue
                dz = self.z_lot[b] - self.z_lot[a]
                nowe = g[a] + CELL * np.hypot(di, dj) + LAMBDA * max(dz, 0) + MU * max(-dz, 0)
                if nowe < g.get(b, np.inf):
                    g[b] = nowe
                    skad[b] = a
                    h = CELL * np.hypot(cel[0] - b[0], cel[1] - b[1])
                    heapq.heappush(kolejka, (nowe + h, b))
        if cel not in skad:
            return None, None
        sciezka = [cel]
        while sciezka[-1] != start:
            sciezka.append(skad[sciezka[-1]])
        return sciezka[::-1], g[cel]

    def dodaj_przeszkody(self, sciezka, start, cel, n):
        pow_ = self.pow_bazowa.copy()
        punkty = np.array([self.do_metrow(i, j) for i, j in sciezka])
        ps, pc = np.array(self.do_metrow(*start)), np.array(self.do_metrow(*cel))
        lista = []
        while len(lista) < n:
            x, y = punkty[rng.integers(len(punkty))] + rng.uniform(-15, 15, size=2)
            R = rng.uniform(*PRZESZKODA_R)
            H = rng.uniform(*PRZESZKODA_H)
            if min(np.hypot(*(np.array([x, y]) - ps)), np.hypot(*(np.array([x, y]) - pc))) < R + 30:
                continue
            maska = np.hypot(self.XX - x, self.YY - y) <= R
            pow_[maska] = np.maximum(pow_[maska], self.grunt[maska] + H)
            lista.append((x, y, R, H))
        self.ustaw_powierzchnie(pow_)
        return lista


# Zadanie 7.2
def lec(model, trasa):
    ref = zageszczona_trasa(trasa, SKALA, START)
    env = WaypointAviary(gui=args.gui, losuj_cel=False)
    env.ustaw_cel(ref[0])
    env.reset()
    wiz = Wizualizacja(env, ref, predkosc=args.predkosc) if args.gui else None
    lot = []
    indeks = 0
    rozbity = False
    dotarl = False
    for krok in range(30 * 180):
        p = env._getDroneStateVector(0)[0:3]
        lot.append(p.copy())
        indeks += int(np.argmin(np.linalg.norm(ref[indeks:indeks + 200] - p, axis=1)))
        cel = min(indeks + int(LOOKAHEAD / 0.05), len(ref) - 1)
        env.ustaw_cel(ref[cel])
        akcja, _ = model.predict(env._computeObs(), deterministic=True)
        env.step(akcja)
        if wiz:
            wiz.krok(p, krok, np.min(np.linalg.norm(ref[indeks:indeks + 200] - p, axis=1)) / SKALA)
        if cel == len(ref) - 1 and np.linalg.norm(p - ref[-1]) < 0.1:
            dotarl = True
            break
        if p[2] < 0.05:
            rozbity = True
            break
    env.close()
    lot = np.array(lot)
    _, e_xy, dz = rozbij_blad(do_mapy(ref, trasa, SKALA, START), do_mapy(lot, trasa, SKALA, START))
    return lot, e_xy, dz, dotarl, rozbity


# Zadanie 7.3
folder = "wyniki/ewaluacja_" + datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(folder, exist_ok=True)
model = PPO.load("model/best_model", device="cpu")
planery = []
for m in args.mapy:
    print("wczytuje", m)
    planery.append(Planer(m))

wyniki = []
przyklady = []
for k in range(args.n):
    planer = planery[k % len(planery)]
    planer.ustaw_powierzchnie(planer.pow_bazowa.copy())
    start, cel = planer.losuj_punkty()
    sciezka, J = planer.astar(start, cel)
    przeszkody = []
    J0 = J
    if sciezka is not None and args.przeszkody > 0:
        przeszkody = planer.dodaj_przeszkody(sciezka, start, cel, args.przeszkody)
        sciezka, J = planer.astar(start, cel)
    if sciezka is None:
        print("trasa", k + 1, "- brak trasy, pomijam")
        continue

    trasa = np.array([(*planer.do_metrow(i, j), planer.z_lot[i, j]) for i, j in sciezka])
    dl = np.sum(np.linalg.norm(np.diff(trasa[:, :2], axis=0), axis=1))
    prosta = np.linalg.norm(trasa[-1, :2] - trasa[0, :2])
    wzn = np.sum(np.clip(np.diff(trasa[:, 2]), 0, None))
    lot, e_xy, dz, dotarl, rozbity = lec(model, trasa)
    bledy = np.sqrt(e_xy ** 2 + dz ** 2)
    opadniecie = max(0.0, -dz.min())
    sukces = dotarl and not rozbity and e_xy.max() < MARGINES_POZ and opadniecie < MARGINES_PION

    w = dict(nr=k + 1, mapa=planer.nazwa,
             start_x=round(trasa[0, 0]), start_y=round(trasa[0, 1]),
             cel_x=round(trasa[-1, 0]), cel_y=round(trasa[-1, 1]),
             przeszkody=len(przeszkody),
             dlugosc_m=round(dl, 1), prosta_m=round(prosta, 1),
             wydluzenie=round(dl / prosta, 3), wznoszenia_m=round(wzn, 1),
             J=round(J, 1), J_bez_przeszkod=round(J0, 1),
             czas_lotu_s=round(len(lot) / 30, 1),
             blad_sredni_m=round(bledy.mean(), 2), blad_max_m=round(bledy.max(), 2),
             blad_poz_max_m=round(e_xy.max(), 2), opadniecie_max_m=round(opadniecie, 2),
             dotarl=int(dotarl), rozbity=int(rozbity), sukces=int(sukces))
    wyniki.append(w)
    przyklady.append((planer, trasa, przeszkody, w))
    np.save(folder + "/trasa_%02d.npy" % (k + 1), trasa)
    np.save(folder + "/lot_%02d.npy" % (k + 1), lot)
    print("trasa %2d/%d %-14s dl=%5.0f m  blad sr=%4.1f  poziomy max=%4.1f  opadniecie=%4.1f m  %s" % (
        k + 1, args.n, planer.nazwa, dl, bledy.mean(), e_xy.max(), opadniecie, "OK" if sukces else "PORAZKA"))

# Zadanie 7.4
with open(folder + "/wyniki.csv", "w", newline="") as f:
    zapis = csv.DictWriter(f, fieldnames=list(wyniki[0].keys()))
    zapis.writeheader()
    zapis.writerows(wyniki)


def kol(nazwa, mapa=None):
    return np.array([w[nazwa] for w in wyniki if mapa is None or w["mapa"] == mapa])


linie = []
linie.append("EWALUACJA - %d tras, przeszkody na trasie: %d, seed: %d" % (len(wyniki), args.przeszkody, args.seed))
linie.append("model: model/best_model.zip")
linie.append("sukces = dotarl, nie rozbil sie, blad poziomy < %.0f m i opadniecie ponizej trasy < %.0f m" % (
    MARGINES_POZ, MARGINES_PION))
linie.append("wszystkie bledy w metrach w skali mapy")
linie.append("")
linie.append("%-16s %5s %8s %9s %11s %11s %10s %9s" % (
    "mapa", "tras", "sukces", "blad_sr", "poz_max", "opadn_max", "wydluz.", "czas_s"))
for mapa in [p.nazwa for p in planery] + [None]:
    if len(kol("nr", mapa)) == 0:
        continue
    linie.append("%-16s %5d %7.0f%% %7.2f m  %8.2f m  %8.2f m  %9.3f %9.1f" % (
        mapa or "RAZEM", len(kol("nr", mapa)), 100 * kol("sukces", mapa).mean(),
        kol("blad_sredni_m", mapa).mean(), kol("blad_poz_max_m", mapa).max(),
        kol("opadniecie_max_m", mapa).max(), kol("wydluzenie", mapa).mean(), kol("czas_lotu_s", mapa).mean()))
linie.append("")
linie.append("rozbicia: %d, nie dotarl: %d" % (kol("rozbity").sum(), (1 - kol("dotarl")).sum()))
tekst = "\n".join(linie)
print()
print(tekst)
with open(folder + "/podsumowanie.txt", "w") as f:
    f.write(tekst + "\n")

# Zadanie 7.5
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for mapa in [p.nazwa for p in planery]:
    ax[0].scatter(kol("blad_poz_max_m", mapa), kol("opadniecie_max_m", mapa), s=40, label=mapa)
ax[0].axvline(MARGINES_POZ, color="r", ls="--")
ax[0].axhline(MARGINES_PION, color="r", ls="--")
ax[0].fill_between([0, MARGINES_POZ], 0, MARGINES_PION, color="g", alpha=0.1, label="strefa bezpieczna")
ax[0].set_xlim(0, max(MARGINES_POZ, kol("blad_poz_max_m").max()) * 1.15)
ax[0].set_ylim(0, max(MARGINES_PION, kol("opadniecie_max_m").max()) * 1.15)
ax[0].set_xlabel("max blad poziomy [m]")
ax[0].set_ylabel("max opadniecie ponizej trasy [m]")
ax[0].set_title("Bezpieczenstwo lotow (1 punkt = 1 trasa)")
ax[0].legend(fontsize=8)
for mapa in [p.nazwa for p in planery]:
    ax[1].scatter(kol("dlugosc_m", mapa), kol("blad_sredni_m", mapa), label=mapa + " sredni")
    ax[1].scatter(kol("dlugosc_m", mapa), kol("blad_max_m", mapa), marker="x", label=mapa + " max")
ax[1].axhline(MARGINES_POZ, color="r", ls="--")
ax[1].set_xlabel("dlugosc trasy [m]")
ax[1].set_ylabel("blad [m]")
ax[1].set_title("Blad a dlugosc trasy")
ax[1].legend(fontsize=8)
ax[2].scatter(kol("wydluzenie"), kol("wznoszenia_m"), c=kol("blad_max_m"), cmap="viridis")
ax[2].set_xlabel("wydluzenie trasy (dlugosc / prosta)")
ax[2].set_ylabel("suma wznoszen [m]")
ax[2].set_title("Charakter tras (kolor = blad max)")
plt.colorbar(ax[2].collections[0], ax=ax[2], label="blad max [m]")
plt.tight_layout()
plt.savefig(folder + "/statystyki.png", dpi=100)

# Zadanie 7.6
fig, axs = plt.subplots(1, len(planery), figsize=(8 * len(planery), 8))
axs = np.atleast_1d(axs)
norma = matplotlib.colors.Normalize(0, MARGINES_POZ)
for ax, planer in zip(axs, planery):
    h_obj = np.nan_to_num(planer.pow_bazowa - planer.grunt)
    ext = [planer.X0, planer.X0 + planer.c * CELL, planer.Y0, planer.Y0 + planer.r * CELL]
    ax.imshow(np.ma.masked_where(planer.brak, h_obj), cmap="gray", vmin=0, vmax=30, extent=ext)
    for p, trasa, przeszkody, w in przyklady:
        if p is not planer:
            continue
        kolor = plt.cm.plasma(norma(w["blad_max_m"]))
        ax.plot(trasa[:, 0], trasa[:, 1], color=kolor, lw=2)
        ax.plot(trasa[0, 0], trasa[0, 1], "o", color=kolor)
        ax.text(trasa[-1, 0], trasa[-1, 1], str(w["nr"]), color="white", fontsize=9)
        for x, y, R, H in przeszkody:
            ax.add_patch(plt.Circle((x, y), R, fill=False, color="magenta", lw=1))
    ax.set_title("Trasy: " + planer.nazwa)
plt.colorbar(plt.cm.ScalarMappable(norm=norma, cmap="plasma"), ax=axs, label="blad max [m]", shrink=0.7)
plt.savefig(folder + "/trasy.png", dpi=100, bbox_inches="tight")

print()
print("zapisano w:", folder)
