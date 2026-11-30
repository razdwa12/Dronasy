import os
import argparse
import warnings
import heapq
from datetime import datetime
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mapa import wczytaj_mape

warnings.filterwarnings("ignore", "All-NaN slice")

# Zadanie 2.0
MAPA = "data/PP_srodka.asc"
LOSUJ = 0
START_XY = (360617, 506096)
CEL_XY = (360460, 507046)
MIN_ODLEGLOSC = 500.0

LOSOWE_PRZESZKODY = 0
NA_TRASIE = 1
PRZESZKODA_R = (10.0, 40.0)
PRZESZKODA_H = (30.0, 80.0)
SEED = None

CELL = 5
D_MIN = 10.0
Z_AGL_MAX = 60.0
MARGIN = 2
LAMBDA = 5.0
MU = 1.0

# Zadanie 2.1
parser = argparse.ArgumentParser()
parser.add_argument("nmpt", nargs="?", default=MAPA)
parser.add_argument("--nmt", default=None)
parser.add_argument("--start", nargs=2, type=float, default=None)
parser.add_argument("--cel", nargs=2, type=float, default=None)
parser.add_argument("--omin", nargs=3, type=float, action="append", default=[],
                    metavar=("X", "Y", "R"))
parser.add_argument("--omin_prost", nargs=4, type=float, action="append", default=[],
                    metavar=("X1", "Y1", "X2", "Y2"))
parser.add_argument("--przeszkody", type=int, default=LOSOWE_PRZESZKODY)
parser.add_argument("--seed", type=int, default=SEED)
args = parser.parse_args()
np.random.seed(args.seed)
nazwa = os.path.splitext(os.path.basename(args.nmpt))[0]

grunt, powierzchnia, X0, Y0 = wczytaj_mape(args.nmpt, args.nmt, CELL)
r, c = grunt.shape
brak = np.isnan(grunt) | np.isnan(powierzchnia)

xs = X0 + (np.arange(c) + 0.5) * CELL
ys = Y0 + r * CELL - (np.arange(r) + 0.5) * CELL
XX, YY = np.meshgrid(xs, ys)

strefy = np.zeros((r, c), dtype=bool)
for x, y, promien in args.omin:
    strefy |= np.hypot(XX - x, YY - y) <= promien
for x1, y1, x2, y2 in args.omin_prost:
    strefy |= (XX >= min(x1, x2)) & (XX <= max(x1, x2)) & (YY >= min(y1, y2)) & (YY <= max(y1, y2))
print("siatka:", r, "x", c, "komorek po", CELL, "m")
print("strefy do ominiecia:", len(args.omin) + len(args.omin_prost))


# Zadanie 2.2
def mapa_kosztu(pow_):
    pow0 = np.where(brak, 0, pow_).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN + 1, 2 * MARGIN + 1))
    z = cv2.dilate(pow0, kernel) + D_MIN
    zak = brak | (z - np.nan_to_num(grunt) > Z_AGL_MAX)
    zak = cv2.dilate(zak.astype(np.uint8), kernel).astype(bool)
    return z, zak | strefy


z_lot, zakaz = mapa_kosztu(powierzchnia)


def do_komorki(x, y):
    return int((Y0 + r * CELL - y) // CELL), int((x - X0) // CELL)


def do_metrow(i, j):
    return X0 + (j + 0.5) * CELL, Y0 + r * CELL - (i + 0.5) * CELL


# Zadanie 2.3
def koszt(a, b):
    d = CELL * np.hypot(b[0] - a[0], b[1] - a[1])
    dz = z_lot[b] - z_lot[a]
    return d + LAMBDA * max(dz, 0) + MU * max(-dz, 0)


def astar(start, cel):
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
            if not (0 <= b[0] < r and 0 <= b[1] < c) or zakaz[b]:
                continue
            nowe = g[a] + koszt(a, b)
            if nowe < g.get(b, np.inf):
                g[b] = nowe
                skad[b] = a
                h = CELL * np.hypot(cel[0] - b[0], cel[1] - b[1])
                heapq.heappush(kolejka, (nowe + h, b))
    if cel not in skad:
        raise SystemExit("brak trasy - cel jest odciety przeszkodami lub strefami")
    sciezka = [cel]
    while sciezka[-1] != start:
        sciezka.append(skad[sciezka[-1]])
    return sciezka[::-1], g[cel]


# Zadanie 2.4
def najblizsza_wolna(i, j):
    wolne = np.argwhere(~zakaz)
    k = np.argmin(np.hypot(wolne[:, 0] - i, wolne[:, 1] - j))
    return tuple(wolne[k])


def losuj_punkty():
    wolne = np.argwhere(~zakaz)
    while True:
        a, b = wolne[np.random.randint(len(wolne), size=2)]
        if CELL * np.hypot(*(a - b)) >= MIN_ODLEGLOSC:
            return tuple(a), tuple(b)


if args.start or args.cel:
    start = najblizsza_wolna(*do_komorki(*(args.start or START_XY)))
    cel = najblizsza_wolna(*do_komorki(*(args.cel or CEL_XY)))
elif LOSUJ == 1:
    start, cel = losuj_punkty()
else:
    start = najblizsza_wolna(*do_komorki(*START_XY))
    cel = najblizsza_wolna(*do_komorki(*CEL_XY))
print("start [m]:", np.round(do_metrow(*start)), "cel [m]:", np.round(do_metrow(*cel)))

# Zadanie 2.5
przeszkody = []
trasa_bez = None
if args.przeszkody > 0:
    sciezka0, J0 = astar(start, cel)
    trasa_bez = np.array([do_metrow(i, j) for i, j in sciezka0])
    p_start = np.array(do_metrow(*start))
    p_cel = np.array(do_metrow(*cel))
    while len(przeszkody) < args.przeszkody:
        if NA_TRASIE == 1:
            k = np.random.randint(len(trasa_bez))
            x, y = trasa_bez[k] + np.random.uniform(-15, 15, size=2)
        else:
            x = np.random.uniform(xs[0], xs[-1])
            y = np.random.uniform(ys[-1], ys[0])
        promien = np.random.uniform(*PRZESZKODA_R)
        wys = np.random.uniform(*PRZESZKODA_H)
        if min(np.hypot(x - p_start[0], y - p_start[1]), np.hypot(x - p_cel[0], y - p_cel[1])) < promien + 30:
            continue
        przeszkody.append((x, y, promien, wys))

    for x, y, promien, wys in przeszkody:
        maska = np.hypot(XX - x, YY - y) <= promien
        powierzchnia[maska] = np.maximum(powierzchnia[maska], grunt[maska] + wys)
        print("przeszkoda: x=%.0f y=%.0f R=%.0f m H=%.0f m" % (x, y, promien, wys))
    z_lot, zakaz = mapa_kosztu(powierzchnia)
    print("koszt J bez przeszkod:", round(J0, 1))

print("zakazane [%]:", round(100 * zakaz.mean(), 2))
sciezka, J = astar(start, cel)

trasa = np.array([(*do_metrow(i, j), z_lot[i, j]) for i, j in sciezka])
dl = np.sum(np.linalg.norm(np.diff(trasa[:, :2], axis=0), axis=1))
wzn = np.sum(np.clip(np.diff(trasa[:, 2]), 0, None))
print("koszt J:", round(J, 1))
print("dlugosc [m]:", round(dl, 1), "prosta [m]:", round(np.linalg.norm(trasa[-1, :2] - trasa[0, :2]), 1))
print("suma wznoszen [m]:", round(wzn, 1))
os.makedirs("trasy", exist_ok=True)
archiwum = "trasy/trasa_" + nazwa + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
teren = np.array([np.nan_to_num(powierzchnia)[i, j] for i, j in sciezka])
np.save(archiwum + ".npy", trasa)
np.savez(archiwum + "_info.npz", teren=teren, d_min=D_MIN, margines_poz=MARGIN * CELL)
print("zapisano:", archiwum + ".npy")

# Zadanie 2.6
h_obj = np.nan_to_num(powierzchnia - grunt)
ext = [X0, X0 + c * CELL, Y0, Y0 + r * CELL]
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
obraz = ax[0].imshow(np.ma.masked_where(brak, h_obj), cmap="viridis", vmin=0, vmax=30, extent=ext)
plt.colorbar(obraz, ax=ax[0], label="wysokosc obiektow nad gruntem [m]", shrink=0.8)
ax[0].imshow(np.ma.masked_where(~zakaz, zakaz), cmap="autumn", alpha=0.6, extent=ext)
if strefy.any():
    ax[0].contour(XX, YY, strefy.astype(float), levels=[0.5], colors="cyan", linewidths=2)
for x, y, promien, wys in przeszkody:
    ax[0].add_patch(plt.Circle((x, y), promien, fill=False, color="magenta", lw=2))
if trasa_bez is not None:
    ax[0].plot(trasa_bez[:, 0], trasa_bez[:, 1], "w--", lw=1, label="bez przeszkod")
ax[0].plot(trasa[:, 0], trasa[:, 1], "r-", lw=2, label="trasa")
ax[0].plot(trasa[0, 0], trasa[0, 1], "wo", ms=8)
ax[0].plot(trasa[-1, 0], trasa[-1, 1], "w*", ms=14)
ax[0].legend(loc="lower right")
ax[0].set_title("Trasa A*: " + nazwa + " (czerwone = zakazane)")
ax[0].set_xlabel("wschod [m, EPSG:2180]")
ax[0].set_ylabel("polnoc [m]")

s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(trasa[:, :2], axis=0), axis=1))])
dol = np.nanmin(grunt) - 5
ax[1].fill_between(s, dol, teren, color="gray", label="teren + obiekty")
ax[1].plot(s, trasa[:, 2], "r-", lw=2, label="wysokosc lotu")
ax[1].set_xlabel("droga [m]")
ax[1].set_ylabel("wysokosc [m n.p.m.]")
ax[1].set_ylim(dol, None)
ax[1].legend()
ax[1].set_title("Profil lotu (przeswit D_MIN = %.0f m)" % D_MIN)
plt.tight_layout()
plt.savefig(archiwum + ".png", dpi=100)
plt.show()
