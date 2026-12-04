"""Code commun aux notebooks de modélisation (GEMS Prize Challenge).

Reprend à l'identique les étapes du notebook 01 : chargement des données, découpage
train / validation / test par masquage de groupes de failles, normalisation des entrées,
métrique du challenge (DTI), U-Net et prédiction sur la carte entière.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn as nn
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi

DATA = Path(__file__).resolve().parent.parent / "data"
FEATURES = DATA / "gems-geodawn-numerical-features.tif"
LABELS = DATA / "existing_faults.tif"
EXAMPLE_SUB = DATA / "example_submission.tif"

ALPHA, BETA, R_PX = 0.2, 0.8, 3  # métrique du challenge (R = 300 m = 3 pixels)
LOG_BANDS = {"deq_n100a15", "ieq_n100a15"}
SPLIT_COLORS = ["#2c7fb8", "#ff7f0e", "#d62798"]  # train, validation, test


# --------------------------------------------------------------------------- données
def load_data():
    """Charge les étiquettes et le masque de zone valide."""
    with rasterio.open(LABELS) as src:
        y = src.read(1)
        meta = dict(transform=src.transform, crs=src.crs, bounds=src.bounds)
    with rasterio.open(FEATURES) as src:
        assert src.transform == meta["transform"] and src.crs == meta["crs"]
        band_codes = [d.split(" - ")[0] for d in src.descriptions]
        valid = np.ones(y.shape, bool)
        for i in range(1, src.count + 1):
            valid &= src.read_masks(i) > 0
    valid &= y >= 0
    b = meta["bounds"]
    meta["extent"] = [b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3]
    return dict(y=y, valid=valid, faults=(y == 1) & valid, band_codes=band_codes, **meta)


def make_split(faults, seed=42, val_frac=0.15, test_frac=0.15, gap_px=3):
    """Option B : groupes de failles (segments à moins de 2*gap_px pixels fusionnés)
    tirés au hasard. Renvoie une carte 0 = fond, 1 = train, 2 = validation, 3 = test."""
    rng = np.random.default_rng(seed)
    eight = np.ones((3, 3), bool)
    grown, n_grp = ndi.label(ndi.binary_dilation(faults, structure=eight, iterations=gap_px), structure=eight)
    group_of_pixel = np.where(faults, grown, 0)
    grp_ids, grp_sizes = np.unique(group_of_pixel[faults], return_counts=True)
    total = faults.sum()
    lut = np.zeros(n_grp + 1, np.int8)
    acc_val = acc_test = 0
    for k in rng.permutation(len(grp_ids)):
        g, s = grp_ids[k], grp_sizes[k]
        if acc_val < val_frac * total:
            lut[g] = 2; acc_val += s
        elif acc_test < test_frac * total:
            lut[g] = 3; acc_test += s
        else:
            lut[g] = 1
    return lut[group_of_pixel]


def load_inputs(valid, band_codes):
    """19 couches normalisées (log pour les couches sismiques, écrêtage p1-p99,
    standardisation) + 1 couche « zone valide »."""
    H, W = valid.shape
    X = np.zeros((len(band_codes) + 1, H, W), "float32")
    with rasterio.open(FEATURES) as src:
        for i, code in enumerate(band_codes):
            v = src.read(i + 1).astype("float32")[valid]
            if code in LOG_BANDS:
                v = np.log1p(np.clip(v, 0, None))
            lo, hi = np.percentile(v, [1, 99])
            v = np.clip(v, lo, hi)
            X[i][valid] = (v - v.mean()) / (v.std() + 1e-6)
    X[-1] = valid
    return X


# --------------------------------------------------------------------------- métrique
_OFFSETS = [(dy, dx, 1 - np.hypot(dy, dx) / R_PX)
            for dy in range(-R_PX, R_PX + 1) for dx in range(-R_PX, R_PX + 1)
            if np.hypot(dy, dx) < R_PX]


def dti(p, G, region, ignore=None, alpha=ALPHA, beta=BETA, eps=1e-9):
    """Indice de Tversky pondéré par la distance (définition de la page du challenge).
    p : probabilités ; G : failles de référence ; region : pixels évalués ;
    ignore : pixels exclus du calcul des fausses alertes (optionnel)."""
    p = np.where(region, p, 0).astype("float32")
    pp = np.pad(p, R_PX)
    best = np.zeros_like(p)
    for dy, dx, k in _OFFSETS:
        np.maximum(best, pp[R_PX + dy:R_PX + dy + p.shape[0], R_PX + dx:R_PX + dx + p.shape[1]] * k, out=best)
    tp = best[G].sum()
    fn = (1 - best[G]).sum()
    K = np.clip(1 - ndi.distance_transform_edt(~G) / R_PX, 0, None)
    fp_map = p * (1 - K)
    if ignore is not None:
        fp_map = np.where(ignore, 0, fp_map)
    fp = fp_map.sum()
    return dict(DTI=tp / (tp + alpha * fp + beta * fn + eps), TP=tp, FP=fp, FN=fn)


# --------------------------------------------------------------------------- post-traitement
def postprocess(p, seuil, binarize=True, thin=True, min_px=5, known=None, buffer=0):
    """Post-traitement retenu (notebook 01, section 8) : seuil, amincissement en lignes,
    suppression des morceaux de moins de min_px pixels, retrait des prédictions à moins de
    buffer pixels des failles connues, mise à 1."""
    from skimage.morphology import remove_small_objects, skeletonize

    keep = p >= seuil
    if thin:
        keep = skeletonize(keep)
    if min_px > 0:
        keep = remove_small_objects(keep, max_size=min_px - 1, connectivity=2)
    if known is not None and buffer > 0:
        keep &= ~ndi.binary_dilation(known, iterations=buffer)
    return keep.astype("float32") if binarize else np.where(keep, p, 0).astype("float32")


# --------------------------------------------------------------------------- modèle
def conv_block(c_in, c_out, dropout=0.0):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
              nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """U-Net à 3 niveaux. Avec dropout=0, identique au modèle du notebook 01."""

    def __init__(self, c_in, base=16, dropout=0.0):
        super().__init__()
        b = base
        self.enc1, self.enc2, self.enc3 = conv_block(c_in, b), conv_block(b, 2 * b), conv_block(2 * b, 4 * b)
        self.bottom = conv_block(4 * b, 8 * b, dropout)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), conv_block(8 * b, 4 * b, dropout)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), conv_block(4 * b, 2 * b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * b, b, 2, 2), conv_block(2 * b, b)
        self.head = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        z = self.bottom(self.pool(e3))
        d = self.dec3(torch.cat([self.up3(z), e3], 1))
        d = self.dec2(torch.cat([self.up2(d), e2], 1))
        d = self.dec1(torch.cat([self.up1(d), e1], 1))
        return self.head(d)


def predict_map(model, X, valid, tile=512, overlap=64, device="cpu"):
    """Prédit la carte entière par fenêtres glissantes, moyenne pondérée sur les recouvrements."""
    model.eval()
    n_in, H, W = X.shape
    step = tile - overlap
    Hp = int(np.ceil((H - overlap) / step)) * step + overlap
    Wp = int(np.ceil((W - overlap) / step)) * step + overlap
    acc = np.zeros((Hp, Wp), "float32"); wsum = np.zeros((Hp, Wp), "float32")
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).clip(max=overlap) / overlap
    wtile = np.outer(ramp, ramp).astype("float32")
    with torch.no_grad():
        for r in range(0, Hp - overlap, step):
            for c in range(0, Wp - overlap, step):
                # fenêtre complétée par des zéros au bord de la carte (sans copier toute la carte)
                h, w = min(tile, H - r), min(tile, W - c)
                if h <= 0 or w <= 0 or not X[-1, r:r + h, c:c + w].any():  # dernière couche = zone valide
                    continue
                xw = np.zeros((n_in, tile, tile), "float32")
                xw[:, :h, :w] = X[:, r:r + h, c:c + w]
                xt = torch.from_numpy(xw[None]).to(device)
                pt = torch.sigmoid(model(xt))[0, 0].cpu().numpy()
                acc[r:r + tile, c:c + tile] += pt * wtile
                wsum[r:r + tile, c:c + tile] += wtile
    p = acc[:H, :W] / np.maximum(wsum[:H, :W], 1e-6)
    return np.where(valid, p, 0).astype("float32")


# --------------------------------------------------------------------------- affichage
split_cmap = ListedColormap(SPLIT_COLORS)
split_legend = [Patch(color=c, label=l) for c, l in zip(SPLIT_COLORS, ["train", "validation", "test"])]


def show_background(ax, valid, extent):
    ax.imshow(np.where(valid, 1.0, np.nan), cmap=ListedColormap(["#f0f0f0"]), extent=extent)


def overlay_split(ax, split, extent, thick=False):
    s = ndi.grey_dilation(split, size=(3, 3)) if thick else split
    ax.imshow(np.ma.masked_equal(s, 0), cmap=split_cmap, vmin=1, vmax=3, extent=extent, interpolation="nearest")


def pick_zooms(split, transform, n=3, size=400):
    """Fenêtres de size x size pixels centrées sur les zones les plus riches en failles cachées."""
    H, W = split.shape
    d = ndi.uniform_filter((split >= 2).astype("float32"), size)
    zooms = []
    for _ in range(n):
        r, c = np.unravel_index(d.argmax(), d.shape)
        r0, c0 = int(np.clip(r - size // 2, 0, H - size)), int(np.clip(c - size // 2, 0, W - size))
        x0, y0 = transform * (c0, r0)
        zooms.append((np.s_[r0:r0 + size, c0:c0 + size],
                      [x0 / 1e3, x0 / 1e3 + size / 10, y0 / 1e3 - size / 10, y0 / 1e3]))
        d[max(r - 600, 0):r + 600, max(c - 600, 0):c + 600] = 0
    return zooms
