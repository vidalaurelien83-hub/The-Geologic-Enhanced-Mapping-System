"""Couches de relief LiDAR (USGS 3DEP 1 m) ramenées sur la grille du challenge (100 m).

Pour chaque tuile LiDAR listée dans data/tnm_items.json :
  1. lecture à distance d'une version réduite (8 m par défaut) - sans télécharger le fichier entier ;
  2. calcul d'indicateurs de relief à cette résolution : pente, courbure, relief résiduel,
     rugosité, linéarité ;
  3. agrégation sur la grille du challenge (EPSG:32611, 100 m) : moyenne, maximum, écart-type.
Les tuiles sont ensuite assemblées (moyenne là où plusieurs projets se recouvrent).

Le résultat de chaque tuile est mis en cache dans data/lidar_cache/ : en cas d'interruption,
relancer la même commande reprend là où le traitement s'était arrêté.

Utilisation (depuis la racine du projet) :
    uv run python Modeles/lidar_features.py --test 4     # test sur 4 tuiles + estimation de la durée
    uv run python Modeles/lidar_features.py              # traitement complet -> data/lidar_features.tif
Options : --res 8 (résolution de lecture en m), --workers 4 (tuiles traitées en parallèle).
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage as ndi
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LINKS = DATA / "tnm_items.json"
LABELS = DATA / "existing_faults.tif"
FEATURES = DATA / "gems-geodawn-numerical-features.tif"

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",   # évite de lister le dossier S3 à chaque ouverture
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_TIMEOUT="60",
)

# Couches finales (ordre du fichier de sortie) et leur description
BANDS = [
    ("slope_mean", "Pente moyenne (degrés) dans la cellule de 100 m"),
    ("slope_max", "Pente maximale (degrés) dans la cellule"),
    ("slope_std", "Écart-type de la pente dans la cellule"),
    ("curv_abs_mean", "Courbure absolue moyenne (laplacien, 1/m) - hauts et pieds d'escarpements"),
    ("curv_abs_max", "Courbure absolue maximale dans la cellule"),
    ("relief_res_std", "Écart-type du relief résiduel (altitude - altitude lissée sur ~200 m)"),
    ("relief_res_range", "Amplitude (max - min) du relief résiduel dans la cellule"),
    ("rough_mean", "Rugosité moyenne (écart-type local de l'altitude sur ~40 m)"),
    ("rough_max", "Rugosité maximale dans la cellule"),
    ("linearity_mean", "Linéarité moyenne (cohérence des directions de pente sur ~100 m, 0-1)"),
    ("linearity_max", "Linéarité maximale dans la cellule"),
    ("lidar_coverage", "Part de la cellule couverte par le LiDAR (0-1)"),
]

# Grandeurs calculées par tuile : (nom, champ fin, type d'agrégation)
#   "mean" -> moyenne pondérée par la couverture lors de l'assemblage ; "max" -> maximum
TILE_STATS = [
    ("slope", "slope", "mean"), ("slope2", "slope2", "mean"), ("slope_max", "slope", "max"),
    ("curv", "curv", "mean"), ("curv_max", "curv", "max"),
    ("res", "res", "mean"), ("res2", "res2", "mean"), ("res_max", "res", "max"), ("res_negmax", "negres", "max"),
    ("rough", "rough", "mean"), ("rough_max", "rough", "max"),
    ("lin", "lin", "mean"), ("lin_max", "lin", "max"),
]


# --------------------------------------------------------------------------- grille cible
def load_target():
    with rasterio.open(LABELS) as src:
        tgt = dict(transform=src.transform, crs=src.crs, shape=(src.height, src.width), profile=src.profile)
        valid = src.read(1) >= 0
    with rasterio.open(FEATURES) as src:
        valid &= src.read_masks(1) > 0
    tgt["valid"] = valid
    return tgt


def tile_name(url):
    return url.rsplit("/", 1)[1].removesuffix(".tif")


# --------------------------------------------------------------------------- indicateurs à haute résolution
def relief_fields(z, r):
    """z : altitude (m) avec NaN hors données ; r : taille de pixel (m)."""
    nan = np.isnan(z)
    zf = np.where(nan, np.nanmean(z), z)                      # remplissage provisoire pour les filtres

    gy, gx = np.gradient(zf, r)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    curv = np.abs(ndi.laplace(zf) / r ** 2)

    res = zf - ndi.gaussian_filter(zf, sigma=100 / r)         # relief résiduel (échelle ~200 m)

    k = max(3, int(round(40 / r)) | 1)                        # fenêtre impaire d'environ 40 m
    m1 = ndi.uniform_filter(zf, k)
    rough = np.sqrt(np.clip(ndi.uniform_filter(zf ** 2, k) - m1 ** 2, 0, None))

    s = 50 / r                                                # tenseur de structure sur ~100 m
    jxx, jyy, jxy = (ndi.gaussian_filter(a, s) for a in (gx * gx, gy * gy, gx * gy))
    lin = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)

    bad = ndi.binary_dilation(nan, iterations=2)              # on retire les bords des zones sans données
    out = dict(slope=slope, slope2=slope ** 2, curv=curv, res=res, res2=res ** 2, negres=-res,
               rough=rough, lin=lin)
    return {k_: np.where(bad, np.nan, v).astype("float32") for k_, v in out.items()}, ~bad


# --------------------------------------------------------------------------- traitement d'une tuile
def process_tile(url, tgt, res_m, cache_dir, attempts=3):
    cache = cache_dir / f"{tile_name(url)}.npz"
    if cache.exists():
        return "cache"
    last_err = None
    for attempt in range(attempts):
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:
                f = max(1, int(round(res_m / src.res[0])))
                h, w = src.height // f, src.width // f
                z = src.read(1, out_shape=(h, w), masked=True).astype("float32").filled(np.nan)
                src_t = src.transform * Affine.scale(src.width / w, src.height / h)
                src_crs, src_bounds = src.crs, src.bounds
            break
        except Exception as e:  # erreur réseau : nouvelle tentative
            last_err = e
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"{tile_name(url)} : échec après {attempts} tentatives ({last_err})")

    # fenêtre correspondante sur la grille cible
    H, W = tgt["shape"]
    b = transform_bounds(src_crs, tgt["crs"], *src_bounds)
    win = from_bounds(*b, tgt["transform"])                   # fenêtre en pixels (non entiers)
    r0, c0 = max(int(np.floor(win.row_off)), 0), max(int(np.floor(win.col_off)), 0)
    r1 = min(int(np.ceil(win.row_off + win.height)), H)
    c1 = min(int(np.ceil(win.col_off + win.width)), W)
    if r1 <= r0 or c1 <= c0 or not tgt["valid"][r0:r1, c0:c1].any():
        np.savez_compressed(cache, empty=True)
        return "hors zone"
    win = Window(c0, r0, c1 - c0, r1 - r0)
    dst_t = rasterio.windows.transform(win, tgt["transform"])

    fields, ok = relief_fields(z, res_m)

    def to_target(a, resampling):
        dst = np.full((win.height, win.width), np.nan, "float32")
        reproject(a, dst, src_transform=src_t, src_crs=src_crs, dst_transform=dst_t, dst_crs=tgt["crs"],
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
        return dst

    out = dict(window=np.array([r0, c0, win.height, win.width]),
               cov=to_target(ok.astype("float32"), Resampling.average))
    for name, field, kind in TILE_STATS:
        out[name] = to_target(fields[field], Resampling.average if kind == "mean" else Resampling.max)
    np.savez_compressed(cache, **out)
    return "ok"


# --------------------------------------------------------------------------- assemblage
def mosaic(urls, tgt, cache_dir):
    H, W = tgt["shape"]
    acc = {n: np.zeros((H, W), "float64") for n, _, k in TILE_STATS if k == "mean"}
    mx = {n: np.full((H, W), np.nan, "float32") for n, _, k in TILE_STATS if k == "max"}
    wsum = np.zeros((H, W), "float64")
    cov = np.zeros((H, W), "float32")
    for url in urls:
        d = np.load(cache_dir / f"{tile_name(url)}.npz")
        if "empty" in d:
            continue
        r0, c0, h, w = d["window"]
        sl = np.s_[r0:r0 + h, c0:c0 + w]
        c = np.nan_to_num(d["cov"])
        wsum[sl] += c
        cov[sl] = np.maximum(cov[sl], c)
        for n in acc:
            acc[n][sl] += np.nan_to_num(d[n]) * c
        for n in mx:
            mx[n][sl] = np.fmax(mx[n][sl], d[n])

    with np.errstate(invalid="ignore", divide="ignore"):
        m = {n: (a / wsum).astype("float32") for n, a in acc.items()}
    std = lambda e1, e2: np.sqrt(np.clip(e2 - e1 ** 2, 0, None))
    layers = dict(
        slope_mean=m["slope"], slope_max=mx["slope_max"], slope_std=std(m["slope"], m["slope2"]),
        curv_abs_mean=m["curv"], curv_abs_max=mx["curv_max"],
        relief_res_std=std(m["res"], m["res2"]), relief_res_range=mx["res_max"] + mx["res_negmax"],
        rough_mean=m["rough"], rough_max=mx["rough_max"],
        linearity_mean=m["lin"], linearity_max=mx["lin_max"],
    )
    nodata = (wsum == 0) | ~tgt["valid"]
    stack = np.stack([np.where(nodata, np.nan, layers[n]) for n, _ in BANDS[:-1]]
                     + [np.where(tgt["valid"], cov, np.nan)]).astype("float32")
    return stack


def write(stack, tgt, path):
    profile = tgt["profile"].copy()
    profile.update(count=stack.shape[0], dtype="float32", nodata=np.nan, compress="deflate", predictor=3,
                   tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(stack)
        for i, (name, desc) in enumerate(BANDS, 1):
            dst.set_band_description(i, f"{name} - {desc}")


# --------------------------------------------------------------------------- programme principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=int, default=0, help="ne traiter que N tuiles réparties sur la zone")
    ap.add_argument("--res", type=float, default=8.0, help="résolution de lecture du LiDAR, en mètres")
    ap.add_argument("--workers", type=int, default=4, help="nombre de tuiles traitées en parallèle")
    args = ap.parse_args()

    urls = json.loads(LINKS.read_text())
    if args.test:
        urls = urls[:: max(1, len(urls) // args.test)][: args.test]
    cache_dir = DATA / f"lidar_cache_{int(args.res)}m"
    cache_dir.mkdir(exist_ok=True)
    out_path = DATA / ("lidar_features_test.tif" if args.test else "lidar_features.tif")

    print(f"{len(urls)} tuiles | lecture à {args.res:g} m | {args.workers} en parallèle | cache : {cache_dir}")
    tgt = load_target()

    t0, status, errors = time.time(), {}, []
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(process_tile, u, tgt, args.res, cache_dir): u for u in urls}
        for fut in tqdm(as_completed(futures), total=len(futures), unit="tuile"):
            try:
                s = fut.result()
                status[s] = status.get(s, 0) + 1
            except Exception as e:
                errors.append(str(e))
    dt = time.time() - t0
    print(f"terminé en {dt / 60:.1f} min | " + ", ".join(f"{k} : {v}" for k, v in status.items()))
    if errors:
        print(f"{len(errors)} tuile(s) en échec (relancer la commande pour réessayer) :")
        for e in errors[:10]:
            print("  ", e)
        return

    if args.test and status.get("ok"):
        n_all = len(json.loads(LINKS.read_text()))
        print(f"estimation pour les {n_all} tuiles : ~{dt / status['ok'] * n_all / 60:.0f} min")

    stack = mosaic(urls, tgt, cache_dir)
    write(stack, tgt, out_path)
    covered = np.isfinite(stack[0]).sum() / tgt["valid"].sum()
    print(f"écrit : {out_path} | {stack.shape[0]} couches | zone utile couverte : {covered:.1%}")


if __name__ == "__main__":
    main()
