# data_utils.py
import os
import cv2
import numpy as np
from astropy.io import fits
from scipy.ndimage import zoom

from config import IMG_SIZE, LOG_LAM_MIN, LOG_LAM_MAX, N_LOG_LAM


TARGET_LOGGRID = np.linspace(LOG_LAM_MIN, LOG_LAM_MAX, N_LOG_LAM, dtype=np.float32)


def _safe_exists_nonempty(p):
    return isinstance(p, str) and os.path.exists(p) and os.path.getsize(p) > 0


def _resize_to(img, size):
    if img.ndim == 2:
        zoom_y = size / img.shape[0]
        zoom_x = size / img.shape[1]
        return zoom(img, (zoom_y, zoom_x), order=1)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def read_fits_image(path, size):
    if not _safe_exists_nonempty(path):
        raise FileNotFoundError(path)

    with fits.open(path, memmap=False, ignore_missing_end=True) as hdul:
        hdu = next((h for h in hdul if getattr(h, "data", None) is not None), None)
        if hdu is None or hdu.data is None:
            raise OSError("Empty FITS HDU")
        arr = np.asarray(hdu.data, dtype=np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    p1, p99 = np.percentile(arr, [1, 99])
    scale = p99 - p1 if (p99 > p1) else 1.0
    arr = np.clip((arr - p1) / scale, 0.0, 1.0)
    arr = _resize_to(arr, size)
    return arr.astype(np.float32)


def _find_col(cols, candidates):
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def read_sdss_spectrum(path):

    if not _safe_exists_nonempty(path):
        raise FileNotFoundError(path)

    with fits.open(path, memmap=False, ignore_missing_end=True) as hdul:
        tab = next((h for h in hdul if getattr(h, "data", None) is not None), None)
        if tab is None or tab.data is None:
            raise OSError("Empty FITS table")

        cols = {c.lower(): c for c in tab.columns.names}

        col_loglam = None
        for k in ["loglam"]:
            if k in cols:
                col_loglam = cols[k]
                break

        col_lam = None
        for k in ["lam", "lambda", "wavelength"]:
            if k in cols:
                col_lam = cols[k]
                break

        col_flux = None
        for k in ["flux"]:
            if k in cols:
                col_flux = cols[k]
                break

        col_ivar = None
        for k in ["ivar", "invvar", "inverse_variance"]:
            if k in cols:
                col_ivar = cols[k]
                break

        if col_loglam is not None:
            loglam = np.asarray(tab.data[col_loglam], dtype=np.float32)
        elif col_lam is not None:
            lam = np.asarray(tab.data[col_lam], dtype=np.float32)
            lam = np.clip(lam, 1e-12, None)
            loglam = np.log10(lam)
        else:
            raise OSError("No wavelength column")

        if col_flux is None:
            raise OSError("No flux column")

        flux = np.asarray(tab.data[col_flux], dtype=np.float32)

        ivar = None
        if col_ivar is not None:
            ivar = np.asarray(tab.data[col_ivar], dtype=np.float32)

    flux = np.asarray(flux, dtype=np.float32).reshape(-1)
    loglam = np.asarray(loglam, dtype=np.float32).reshape(-1)

    obs_valid = np.isfinite(flux) & np.isfinite(loglam)

    if ivar is not None:
        obs_valid &= np.isfinite(ivar) & (ivar > 0.0)

    if obs_valid.sum() < 16:
        # fallback più permissivo
        obs_valid = np.isfinite(flux) & np.isfinite(loglam)

    if obs_valid.sum() < 16:
        raise ValueError("Troppi pochi punti validi nello spettro SDSS")

    return flux, loglam, obs_valid.astype(bool)


def _get_redshift_or_fail(entry):
    for key in ("z", "redshift", "spec_z", "zspec", "Z"):
        if key in entry:
            v = entry[key]
            if v is None or v == "":
                continue
            try:
                z = float(v)
                if np.isfinite(z) and (-0.01 < z < 10.0):
                    return z
            except Exception:
                pass
    raise ValueError(f"Redshift mancante o non valido nell'entry: chiavi presenti={list(entry.keys())}")


def _clean_1d_pair(x, y):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]

    if x.size < 16:
        raise ValueError("Troppi pochi punti finiti nello spettro")

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    xu, inv = np.unique(x, return_inverse=True)
    if xu.size < 16:
        raise ValueError("Troppi pochi punti unici nello spettro")

    if xu.size != x.size:
        sums = np.zeros(xu.shape[0], dtype=np.float64)
        cnts = np.zeros(xu.shape[0], dtype=np.int64)
        np.add.at(sums, inv, y.astype(np.float64))
        np.add.at(cnts, inv, 1)
        y = (sums / np.maximum(cnts, 1)).astype(np.float32)
        x = xu.astype(np.float32)

    if not np.all(np.diff(x) > 0):
        raise ValueError("Asse spettrale non strettamente crescente dopo la pulizia")

    return x.astype(np.float32), y.astype(np.float32)


def robust_normalize_valid(flux, mask):
    valid = mask > 0.5
    if valid.sum() < 16:
        return flux.astype(np.float32), np.float32(1.0)

    vals = flux[valid]
    vals = vals[np.isfinite(vals)]

    if vals.size < 16:
        return flux.astype(np.float32), np.float32(1.0)

    med = np.median(vals)
    if (not np.isfinite(med)) or (abs(med) < 1e-6):
        med = np.percentile(np.abs(vals), 75)

    if (not np.isfinite(med)) or (abs(med) < 1e-6):
        med = 1.0

    flux_norm = flux / med
    flux_norm = np.nan_to_num(flux_norm, nan=0.0, posinf=0.0, neginf=0.0)
    return flux_norm.astype(np.float32), np.float32(med)


def interp_spectrum_to_rest_frame(flux, loglam, z, obs_valid=None):
    z = float(z)
    if not np.isfinite(z) or (1.0 + z) <= 0.0:
        raise ValueError(f"Redshift non valido: z={z}")

    flux = np.asarray(flux, dtype=np.float32).reshape(-1)
    loglam = np.asarray(loglam, dtype=np.float32).reshape(-1)

    if obs_valid is None:
        obs_valid = np.isfinite(flux) & np.isfinite(loglam)
    else:
        obs_valid = np.asarray(obs_valid, dtype=bool).reshape(-1)
        if obs_valid.shape[0] != flux.shape[0]:
            raise ValueError("obs_valid ha shape incompatibile con flux/loglam")

    if obs_valid.sum() < 16:
        raise ValueError("Troppi pochi punti validi prima dell'interpolazione")

    loglam_rest = loglam - np.log10(1.0 + z)

    x, y = _clean_1d_pair(loglam_rest[obs_valid], flux[obs_valid])

    valid = (TARGET_LOGGRID >= x[0]) & (TARGET_LOGGRID <= x[-1])
    if valid.sum() < 16:
        raise ValueError("Copertura insufficiente della griglia target")

    out = np.interp(TARGET_LOGGRID, x, y, left=0.0, right=0.0).astype(np.float32)

    mask = valid.astype(np.float32)
    y_norm, scale = robust_normalize_valid(out, mask)

    y_norm[~valid] = 0.0
    y_norm = np.nan_to_num(y_norm, nan=0.0, posinf=0.0, neginf=0.0)

    return y_norm.astype(np.float32), mask.astype(np.float32), scale


def load_example(entry):
 
    entry = dict(entry)

    for key in ["fits_g", "fits_r", "fits_i", "fits_z", "spec"]:
        if key in entry and isinstance(entry[key], str):
            entry[key] = entry[key].replace("tesi-finale", "galaxy-spec")

    g = read_fits_image(entry["fits_g"], IMG_SIZE)[..., None]
    r = read_fits_image(entry["fits_r"], IMG_SIZE)[..., None]
    i = read_fits_image(entry["fits_i"], IMG_SIZE)[..., None]
    z_band = read_fits_image(entry["fits_z"], IMG_SIZE)[..., None]

    img4 = np.concatenate([g, r, i, z_band], axis=-1).astype(np.float32)
    img4 = np.nan_to_num(img4, nan=0.0, posinf=0.0, neginf=0.0)

    flux, loglam, obs_valid = read_sdss_spectrum(entry["spec"])
    redshift = _get_redshift_or_fail(entry)

    y_norm, mask, _scale = interp_spectrum_to_rest_frame(flux, loglam, redshift, obs_valid=obs_valid)

    y_pack = np.stack([y_norm, mask], axis=-1).astype(np.float32)
    return img4, y_pack