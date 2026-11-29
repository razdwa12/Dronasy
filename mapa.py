import numpy as np
import cv2


def load_asc(path):
    header = {}
    with open(path) as f:
        for _ in range(6):
            k, v = f.readline().split()
            header[k.lower()] = float(v)
    dem = np.loadtxt(path, skiprows=6, dtype=np.float32)
    dem[dem == header["nodata_value"]] = np.nan
    return dem, header


def zgrub(dem, k, funkcja):
    r, c = dem.shape[0] // k, dem.shape[1] // k
    bloki = dem[dem.shape[0] - r * k:, :c * k].reshape(r, k, c, k)
    return funkcja(bloki, axis=(1, 3))


def grunt_z_nmpt(pow_min, cell, promien=40.0):
    brak = np.isnan(pow_min)
    obraz = np.where(brak, np.nanmax(pow_min), pow_min).astype(np.float32)
    n = int(promien / cell)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    grunt = cv2.morphologyEx(obraz, cv2.MORPH_OPEN, kernel)
    grunt = cv2.GaussianBlur(grunt, (0, 0), n / 3)
    grunt = np.minimum(grunt, obraz)
    grunt[brak] = np.nan
    return grunt


def wczytaj_mape(nmpt_path, nmt_path=None, cell=5):
    nmpt, h = load_asc(nmpt_path)
    k = int(round(cell / h["cellsize"]))
    powierzchnia = zgrub(nmpt, k, np.nanmax)
    if nmt_path is None:
        grunt = grunt_z_nmpt(zgrub(nmpt, k, np.nanmin), cell)
    else:
        nmt, ht = load_asc(nmt_path)
        kt = int(round(cell / ht["cellsize"]))
        grunt = zgrub(nmt, kt, np.nanmin)
        r = min(grunt.shape[0], powierzchnia.shape[0])
        c = min(grunt.shape[1], powierzchnia.shape[1])
        grunt = grunt[-r:, :c]
        powierzchnia = powierzchnia[-r:, :c]
    x0 = h.get("xllcenter", h.get("xllcorner"))
    y0 = h.get("yllcenter", h.get("yllcorner"))
    return grunt, powierzchnia, x0, y0
