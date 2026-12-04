"""Relief LiDAR à 10 m, aligné sur la grille du challenge (1 pixel de 100 m = 10 x 10 pixels de 10 m).

Sert d'entrée à la branche LiDAR du U-Net v4 (notebook 04). Deux étapes :
  1. Altitude : chaque tuile USGS 3DEP 1 m est lue à distance à 8 m, puis reprojetée à 10 m
     sur la grille du challenge (EPSG:32611). Les tuiles sont assemblées dans z_10m.npy.
     Une tuile déjà traitée est notée dans done_tiles.json : relancer la commande reprend
     là où elle s'était arrêtée.
  2. Relief : calcul par blocs (avec marge, donc sans effet de bord entre tuiles) de 3 canaux,
     enregistrés en entiers 0-255 dans lidar_10m.npy (forme H x W x 3, ~3,7 Go) :
       0 : pente (degrés, 0-60)
       1 : courbure (laplacien, signée : < 0 = haut d'escarpement, > 0 = pied d'escarpement)
       2 : relief résiduel (altitude - altitude lissée sur ~200 m, signé)
     La valeur 0 sur les 3 canaux signifie « pas de LiDAR ».

Les fichiers (~9 Go) sont écrits hors de OneDrive, dans C:/gems_data par défaut
(variable d'environnement GEMS_FINE_DIR pour changer).

Utilisation (depuis la racine du projet) :
    uv run python Modeles/lidar_fine.py --test 6       # 6 tuiles : vérification des échelles + durée estimée
    uv run python Modeles/lidar_fine.py                # traitement complet (reprend les tuiles du test)
    uv run python Modeles/lidar_fine.py --relief-only  # refait seulement l'étape 2 (ex. nouvelles échelles)
"""
import argparse
import json
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage as ndi
from tqdm import tqdm

from lidar_features import GDAL_ENV, LINKS, load_target, tile_name

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

OUT_DIR = Path(os.environ.get("GEMS_FINE_DIR", "C:/gems_data"))
Z_PATH, Q_PATH = OUT_DIR / "z_10m.npy", OUT_DIR / "lidar_10m.npy"
DONE_PATH, META_PATH = OUT_DIR / "done_tiles.json", OUT_DIR / "lidar_10m_meta.json"

FACTOR = 10            # 100 m / 10 m
RES = 100 / FACTOR     # taille de pixel fine (m)
READ_RES = 8           # résolution de lecture des tuiles (m)

# Échelles de codage 0-255 (vérifiées avec --test : la part de valeurs saturées doit rester faible)
SLOPE_MAX = 60.0       # degrés -> 1..255 linéaire
CURV_S = 0.01          # 1/m    -> 128 + 127 * tanh(courbure / CURV_S)
RES_S = 10.0           # m      -> 128 + 127 * tanh(relief / RES_S)
SMOOTH_SIGMA = 100 / RES   # lissage du relief résiduel : sigma = 100 m

# le serveur USGS est parfois très lent : délai et nombre d'essais plus larges que pour lidar_features.py
FINE_GDAL_ENV = {**GDAL_ENV, "GDAL_HTTP_TIMEOUT": "300", "GDAL_HTTP_MAX_RETRY": "8", "GDAL_HTTP_RETRY_DELAY": "5"}

BLOCK, HALO = 3072, 48     # blocs de calcul de l'étape 2 (pixels fins) et marge


# --------------------------------------------------------------------------- étape 1 : altitude
def read_tile(url, attempts=5):
    last = None
    for a in range(attempts):
        try:
            with rasterio.Env(**FINE_GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:
                f = max(1, int(round(READ_RES / src.res[0])))
                h, w = src.height // f, src.width // f
                z = src.read(1, out_shape=(h, w), masked=True).astype("float32").filled(np.nan)
                return z, src.transform * Affine.scale(src.width / w, src.height / h), src.crs, src.bounds
        except Exception as e:
            last = e
            time.sleep(10 * (a + 1))
    raise RuntimeError(f"{tile_name(url)} : échec après {attempts} tentatives ({last})")


def place_tile(url, tgt, z_mm, lock):
    """Reprojette une tuile à 10 m et la copie dans z_mm là où il n'y a pas encore de donnée.
    Renvoie (statut, fenêtre fine) ; la fenêtre sert au mode test."""
    z, src_t, src_crs, src_bounds = read_tile(url)
    H, W = tgt["shape"]
    b = transform_bounds(src_crs, tgt["crs"], *src_bounds)
    win = from_bounds(*b, tgt["transform"])
    r0, c0 = max(int(np.floor(win.row_off)), 0), max(int(np.floor(win.col_off)), 0)
    r1 = min(int(np.ceil(win.row_off + win.height)), H)
    c1 = min(int(np.ceil(win.col_off + win.width)), W)
    if r1 <= r0 or c1 <= c0 or not tgt["valid"][r0:r1, c0:c1].any():
        return "hors zone", None
    R0, C0, R1, C1 = r0 * FACTOR, c0 * FACTOR, r1 * FACTOR, c1 * FACTOR
    dst_t = tgt["transform"] * Affine.translation(c0, r0) * Affine.scale(1 / FACTOR)
    dst = np.full((R1 - R0, C1 - C0), np.nan, "float32")
    reproject(z, dst, src_transform=src_t, src_crs=src_crs, dst_transform=dst_t, dst_crs=tgt["crs"],
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    with lock:
        blk = np.array(z_mm[R0:R1, C0:C1])
        new = np.isnan(blk) & np.isfinite(dst)
        if new.any():
            blk[new] = dst[new]
            z_mm[R0:R1, C0:C1] = blk
    return "ok", (R0, C0, R1, C1)


def open_z(shape):
    if Z_PATH.exists():
        return np.load(Z_PATH, mmap_mode="r+")
    print(f"création de {Z_PATH} ({shape[0] * shape[1] * 4 / 1e9:.1f} Go)")
    z = np.lib.format.open_memmap(Z_PATH, mode="w+", dtype="float32", shape=shape)
    for i in range(0, shape[0], 2000):
        z[i:i + 2000] = np.nan
    z.flush()
    return z


# --------------------------------------------------------------------------- étape 2 : relief
def relief(z):
    """Pente, courbure, relief résiduel à 10 m. z : altitude avec NaN hors données."""
    m = np.isfinite(z)
    zf = np.where(m, z, 0).astype("float32")
    g = ndi.gaussian_filter(zf, SMOOTH_SIGMA)
    gm = ndi.gaussian_filter(m.astype("float32"), SMOOTH_SIGMA)
    zs = g / np.maximum(gm, 1e-3)                      # altitude lissée (convolution normalisée)
    zfill = np.where(m, zf, zs)
    gy, gx = np.gradient(zfill, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    curv = ndi.laplace(zfill) / RES ** 2
    res = zfill - zs
    ok = ~ndi.binary_dilation(~m, iterations=2)
    return slope, curv, res, ok


def encode(slope, curv, res, ok):
    q = np.empty(slope.shape + (3,), "uint8")
    q[..., 0] = 1 + np.rint(254 * np.clip(slope / SLOPE_MAX, 0, 1))
    q[..., 1] = 128 + np.rint(127 * np.tanh(curv / CURV_S))
    q[..., 2] = 128 + np.rint(127 * np.tanh(res / RES_S))
    q[~ok] = 0
    return q


def relief_block(i, j, z_mm, q_mm, valid_f, stats=None):
    H, W = z_mm.shape
    i1, j1 = min(i + BLOCK, H), min(j + BLOCK, W)
    if not valid_f[i // FACTOR:(i1 - 1) // FACTOR + 1, j // FACTOR:(j1 - 1) // FACTOR + 1].any():
        return 0
    a0, b0 = max(i - HALO, 0), max(j - HALO, 0)
    a1, b1 = min(i1 + HALO, H), min(j1 + HALO, W)
    z = np.array(z_mm[a0:a1, b0:b1])
    if not np.isfinite(z).any():
        return 0
    slope, curv, res, ok = relief(z)
    inner = np.s_[i - a0:i1 - a0, j - b0:j1 - b0]
    slope, curv, res, ok = slope[inner], curv[inner], res[inner], ok[inner]
    q_mm[i:i1, j:j1] = encode(slope, curv, res, ok)
    if stats is not None and ok.any():
        stats.append((slope[ok][::97], curv[ok][::97], res[ok][::97]))
    return int(ok.sum())


def run_relief(z_mm, tgt, blocks=None, workers=4, stats=None):
    H, W = z_mm.shape
    if Q_PATH.exists():
        q_mm = np.load(Q_PATH, mmap_mode="r+")
    else:
        q_mm = np.lib.format.open_memmap(Q_PATH, mode="w+", dtype="uint8", shape=(H, W, 3))
    valid_f = ndi.binary_dilation(tgt["valid"], iterations=1)
    if blocks is None:
        blocks = [(i, j) for i in range(0, H, BLOCK) for j in range(0, W, BLOCK)]
    n_px = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(relief_block, i, j, z_mm, q_mm, valid_f, stats) for i, j in blocks]
        for f in tqdm(as_completed(futs), total=len(futs), unit="bloc", desc="relief"):
            n_px += f.result()
    q_mm.flush()
    return n_px


def n_blocks_valid(tgt, shape):
    v = ndi.binary_dilation(tgt["valid"], iterations=1)
    s = BLOCK // FACTOR
    return sum(v[i:i + s, j:j + s].any() for i in range(0, v.shape[0], s) for j in range(0, v.shape[1], s))


def write_meta(tgt, shape):
    t = tgt["transform"] * Affine.scale(1 / FACTOR)
    META_PATH.write_text(json.dumps(dict(
        shape=list(shape), factor=FACTOR, res_m=RES, transform=list(t)[:6], crs=tgt["crs"].to_wkt(),
        channels=["pente", "courbure", "relief_residuel"],
        coding=dict(slope_max=SLOPE_MAX, curv_s=CURV_S, res_s=RES_S, nodata=0)), indent=1))


# --------------------------------------------------------------------------- programme principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=int, default=0, help="ne traiter que N tuiles (vérification + durée)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--relief-only", action="store_true", help="refaire seulement l'étape 2")
    ap.add_argument("--ignore-failed", action="store_true",
                    help="passer à l'étape 2 même si des tuiles ont échoué (elles resteront sans LiDAR)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tgt = load_target()
    H, W = tgt["shape"]
    shape = (H * FACTOR, W * FACTOR)
    z_mm = open_z(shape)
    write_meta(tgt, shape)

    urls = json.loads(LINKS.read_text())
    if args.test:
        urls = urls[:: max(1, len(urls) // args.test)][: args.test]
    done = json.loads(DONE_PATH.read_text()) if DONE_PATH.exists() else {}
    todo = [u for u in urls if tile_name(u) not in done]
    print(f"{len(urls)} tuiles ({len(urls) - len(todo)} déjà faites) | sortie : {OUT_DIR}")

    windows, errors, t0 = [], [], time.time()
    if not args.relief_only and todo:
        lock = threading.Lock()
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(place_tile, u, tgt, z_mm, lock): u for u in todo}
            for k, f in enumerate(tqdm(as_completed(futs), total=len(futs), unit="tuile", desc="altitude"), 1):
                try:
                    status, win = f.result()
                    with lock:
                        done[tile_name(futs[f])] = status
                    if win:
                        windows.append(win)
                except Exception as e:
                    errors.append(str(e))
                if k % 20 == 0:
                    with lock:
                        DONE_PATH.write_text(json.dumps(done))
        z_mm.flush()
        DONE_PATH.write_text(json.dumps(done))
    t_alt = time.time() - t0
    if errors:
        print(f"{len(errors)} tuile(s) en échec (relancer la commande pour réessayer) :")
        for e in errors[:10]:
            print("  ", e)
        if not args.ignore_failed:
            return
        print("--ignore-failed : on continue, ces tuiles resteront sans LiDAR")

    stats = [] if args.test else None
    blocks = None
    if args.test:  # seulement les blocs touchés par les tuiles du test
        blocks = sorted({(i, j) for R0, C0, R1, C1 in windows
                         for i in range(R0 // BLOCK * BLOCK, R1, BLOCK)
                         for j in range(C0 // BLOCK * BLOCK, C1, BLOCK)})
    t1 = time.time()
    n_px = run_relief(z_mm, tgt, blocks, args.workers, stats)
    t_rel = time.time() - t1
    print(f"altitude : {t_alt / 60:.1f} min | relief : {t_rel / 60:.1f} min | pixels LiDAR codés : {n_px:,}")

    if args.test and stats:
        s, c, r = (np.concatenate(a) for a in zip(*stats))
        print("percentiles 1 / 50 / 99 :")
        print(f"  pente (deg)       : {np.percentile(s, [1, 50, 99]).round(2)}  | saturé (> {SLOPE_MAX:g}) : {(s > SLOPE_MAX).mean():.2%}")
        print(f"  courbure (1/m)    : {np.percentile(c, [1, 50, 99]).round(4)}  | saturé (|x| > 3 x {CURV_S}) : {(np.abs(c) > 3 * CURV_S).mean():.2%}")
        print(f"  relief résid. (m) : {np.percentile(r, [1, 50, 99]).round(2)}  | saturé (|x| > 3 x {RES_S:g}) : {(np.abs(r) > 3 * RES_S).mean():.2%}")
        n_ok = sum(1 for u in urls if done.get(tile_name(u)) == "ok")
        if n_ok and windows:
            n_all = len(json.loads(LINKS.read_text()))
            print(f"estimation pour les {n_all} tuiles : altitude ~{t_alt / len(todo) * n_all / 60:.0f} min "
                  f"+ relief ~{t_rel / max(len(blocks), 1) * n_blocks_valid(tgt, z_mm.shape) / 60:.0f} min")
    print(f"écrit : {Q_PATH}")


if __name__ == "__main__":
    main()
