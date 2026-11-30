import numpy as np


def zageszczona_trasa(trasa, skala, start, krok=0.05):
    ref = (trasa - trasa[0]) * skala + start
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))])
    s_gesto = np.arange(0, s[-1], krok)
    return np.column_stack([np.interp(s_gesto, s, ref[:, k]) for k in range(3)])


def do_mapy(punkty_sym, trasa, skala, start):
    return (punkty_sym - start) / skala + trasa[0]


def rozbij_blad(ref_mapa, lot_mapa):
    s_ref = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ref_mapa[:, :2], axis=0), axis=1))])
    s = np.zeros(len(lot_mapa))
    e_xy = np.zeros(len(lot_mapa))
    dz = np.zeros(len(lot_mapa))
    for n, p in enumerate(lot_mapa):
        k = np.argmin(np.linalg.norm(ref_mapa - p, axis=1))
        s[n] = s_ref[k]
        e_xy[n] = np.linalg.norm(p[:2] - ref_mapa[k, :2])
        dz[n] = p[2] - ref_mapa[k, 2]
    return s, e_xy, dz
