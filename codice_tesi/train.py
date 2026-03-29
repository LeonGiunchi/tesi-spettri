import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
import pickle
import time
import random
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import mixed_precision
from tqdm import tqdm
from tqdm.keras import TqdmCallback
from absl import logging as absl_logging

from config import (
    INDEX_PKL,
    OUTPUT_DIR,
    EPOCHS,
    BATCH_SIZE,
    SEED,
    IMG_SIZE,
    N_LOG_LAM,
)
from data_utils import load_example
from model import build_model

absl_logging.set_verbosity(absl_logging.ERROR)

try:
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
except Exception:
    gpus = []

USE_MIXED_PRECISION = len(gpus) > 0
mixed_precision.set_global_policy("mixed_float16" if USE_MIXED_PRECISION else "float32")

print("TensorFlow version:", tf.__version__, flush=True)
print("Built with CUDA:", tf.test.is_built_with_cuda(), flush=True)
print("GPU visibili:", gpus, flush=True)
print("Mixed precision:", "mixed_float16" if USE_MIXED_PRECISION else "float32", flush=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def normalize_entry_paths(entry):
    entry = dict(entry)

    for key in ["fits_g", "fits_r", "fits_i", "fits_z", "spec"]:
        p = entry.get(key, None)
        if not isinstance(p, str):
            continue

        p = p.replace("tesi-finale", "galaxy-spec")

        candidates = [p]

        if p.startswith("/home/sharon/galaxy-spec/"):
            candidates.insert(
                0,
                p.replace("/home/sharon/galaxy-spec/", "/workspace/galaxy-spec/")
            )

        for c in candidates:
            if os.path.exists(c):
                p = c
                break

        entry[key] = p

    return entry


def normalize_entries(entries):
    return [normalize_entry_paths(e) for e in entries]

#carichiamo indici
def load_index():
    with open(INDEX_PKL, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        if all(k in data for k in ["train", "val", "test"]):
            return data["train"], data["val"], data["test"]
        raise ValueError(
        )

    if isinstance(data, (list, tuple)) and len(data) == 3:
        return data[0], data[1], data[2]

    raise ValueError(
    )


def sanitize_entries(entries):
    keys = ["fits_g", "fits_r", "fits_i", "fits_z", "spec"]
    keep = []
    miss = 0
    empty = 0

    for e in entries:
        ok = True
        for k in keys:
            p = e.get(k, "")
            if not p or not os.path.exists(p):
                ok = False
                miss += 1
                break
            try:
                if os.path.getsize(p) == 0:
                    ok = False
                    empty += 1
                    break
            except OSError:
                ok = False
                miss += 1
                break
        if ok:
            keep.append(e)

    return keep, miss, empty


def _parse_json_tensor_with_ok(x: tf.Tensor):
    try:
        d = json.loads(x.numpy().decode("utf-8"))
        d = normalize_entry_paths(d)
        img4, y_pack = load_example(d)
        ok = 1
    except Exception:
        img4 = np.zeros((IMG_SIZE, IMG_SIZE, 4), np.float32)
        y_pack = np.zeros((N_LOG_LAM, 2), np.float32)
        ok = 0

    return img4.astype(np.float32), y_pack.astype(np.float32), np.int32(ok)


def augment(img, y):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
    img = tf.image.rot90(img, k)
    noise = tf.random.normal(tf.shape(img), mean=0.0, stddev=0.005, dtype=img.dtype)
    img = tf.clip_by_value(img + noise, 0.0, 1.0)
    return img, y


def make_dataset(entries, batch_size, training: bool):
    json_strings = [json.dumps(e) for e in entries]
    ds = tf.data.Dataset.from_tensor_slices(json_strings)

    opts = tf.data.Options()
    opts.experimental_deterministic = not training
    ds = ds.with_options(opts)

    if training:
        buf = min(len(entries), max(4 * batch_size, 10_000))
        if buf <= 0:
            raise ValueError("Dataset di training vuoto dopo la sanitizzazione.")
        ds = ds.shuffle(buf, seed=SEED, reshuffle_each_iteration=True)

    def _pyloader(x):
        img, y, ok = tf.py_function(
            func=_parse_json_tensor_with_ok,
            inp=[x],
            Tout=[tf.float32, tf.float32, tf.int32],
        )
        img.set_shape([IMG_SIZE, IMG_SIZE, 4])
        y.set_shape([N_LOG_LAM, 2])
        ok.set_shape([])
        return img, y, ok

    ds = ds.map(_pyloader, num_parallel_calls=tf.data.AUTOTUNE)

    def _finite_and_ok(img, y, ok):
        finite_img = tf.reduce_all(tf.math.is_finite(img))
        finite_y = tf.reduce_all(tf.math.is_finite(y))
        has_valid = tf.reduce_any(y[..., 1] > 0.5)
        return tf.logical_and(
            tf.equal(ok, 1),
            tf.logical_and(finite_img, tf.logical_and(finite_y, has_valid))
        )

    ds = ds.filter(_finite_and_ok)
    ds = ds.map(lambda img, y, ok: (img, y), num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size, drop_remainder=training)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ======================= LOSS / METRICHE MASKATE =======================

def _unpack_y(y_true_packed):
    y_true = tf.cast(y_true_packed[..., 0], tf.float32)
    mask = tf.cast(y_true_packed[..., 1], tf.float32)
    return y_true, mask


def _masked_mean(x, mask, axis=-1, eps=1e-6):
    mask = tf.cast(mask, x.dtype)
    num = tf.reduce_sum(x * mask, axis=axis)
    den = tf.reduce_sum(mask, axis=axis) + eps
    return num / den


def _weighted_masked_mean(x, mask, weights=None, axis=-1, eps=1e-6):
    mask = tf.cast(mask, x.dtype)
    if weights is None:
        w = mask
    else:
        w = tf.cast(weights, x.dtype) * mask
    num = tf.reduce_sum(x * w, axis=axis)
    den = tf.reduce_sum(w, axis=axis) + eps
    return num / den


def _huber_elementwise(err, delta):
    ae = tf.abs(err)
    quad = 0.5 * tf.square(err)
    lin = delta * (ae - 0.5 * delta)
    return tf.where(ae <= delta, quad, lin)


def _smooth_1d(y, k=41):
    y3 = y[..., tf.newaxis]  # [B, L, 1]
    kernel = tf.ones([k, 1, 1], dtype=y.dtype) / tf.cast(k, y.dtype)
    s3 = tf.nn.conv1d(y3, filters=kernel, stride=1, padding="SAME")
    return tf.squeeze(s3, axis=-1)


def _structure_maps(y_true, mask, smooth_k=41, max_w=10.0):

    y_true = tf.cast(y_true, tf.float32)
    mask = tf.cast(mask, tf.float32)

    smooth_true = _smooth_1d(y_true, k=smooth_k)
    detail_true = (y_true - smooth_true) * mask

    dy_true = y_true[..., 1:] - y_true[..., :-1]
    mask1 = mask[..., 1:] * mask[..., :-1]

    ddy_true = dy_true[..., 1:] - dy_true[..., :-1]
    mask2 = mask1[..., 1:] * mask1[..., :-1]

    detail_scale = tf.stop_gradient(
        _masked_mean(tf.abs(detail_true), mask, axis=-1)[..., None] + 1e-6
    )
    curv_scale = tf.stop_gradient(
        _masked_mean(tf.abs(ddy_true), mask2, axis=-1)[..., None] + 1e-6
    )

    detail_score = tf.abs(detail_true) / detail_scale
    curv_core = tf.abs(ddy_true) / curv_scale
    curv_score = tf.pad(curv_core, [[0, 0], [1, 1]], constant_values=0.0)

    point_w = (
        1.0
        + 2.6 * tf.tanh(detail_score / 1.5)
        + 2.0 * tf.tanh(curv_score / 1.5)
    )
    point_w = tf.clip_by_value(point_w, 1.0, max_w)
    point_w = 1.0 + (point_w - 1.0) * mask

    extrema_mask = tf.cast(
        tf.logical_or(detail_score > 1.25, curv_score > 1.25),
        tf.float32
    ) * mask

    return smooth_true, detail_true, dy_true, ddy_true, mask1, mask2, point_w, extrema_mask


def _corr_loss(y_true, y_pred, mask):
    mean_t = _masked_mean(y_true, mask, axis=-1)[..., None]
    mean_p = _masked_mean(y_pred, mask, axis=-1)[..., None]

    yt = (y_true - mean_t) * mask
    yp = (y_pred - mean_p) * mask

    cov = tf.reduce_sum(yt * yp, axis=-1)
    den = tf.sqrt(
        tf.reduce_sum(tf.square(yt), axis=-1) *
        tf.reduce_sum(tf.square(yp), axis=-1) + 1e-8
    )
    corr = cov / den
    return 1.0 - corr, corr


def spectral_loss_v4(
    y_true_packed,
    y_pred,
    delta_flux=0.04,
    delta_detail=0.03,
    delta_der=0.03,
    delta_curv=0.03,
    delta_ext=0.04,
    smooth_k=41,
    w_detail=1.8,
    w_grad=1.4,
    w_curv=0.9,
    w_extrema=2.8,
    w_corr=0.05,
):
    y_true, mask = _unpack_y(y_true_packed)
    y_pred = tf.cast(y_pred, tf.float32)

    (
        smooth_true,
        detail_true,
        dy_true,
        ddy_true,
        mask1,
        mask2,
        point_w,
        extrema_mask,
    ) = _structure_maps(y_true, mask, smooth_k=smooth_k, max_w=10.0)

    smooth_pred = _smooth_1d(y_pred, k=smooth_k)
    detail_pred = (y_pred - smooth_pred) * mask

    err = y_true - y_pred
    loss_flux = _weighted_masked_mean(
        _huber_elementwise(err, delta_flux),
        mask,
        weights=point_w,
        axis=-1,
    )

    loss_detail = _weighted_masked_mean(
        _huber_elementwise(detail_true - detail_pred, delta_detail),
        mask,
        weights=point_w,
        axis=-1,
    )

    dy_pred = y_pred[..., 1:] - y_pred[..., :-1]
    w1 = 0.5 * (point_w[..., 1:] + point_w[..., :-1])

    loss_grad = _weighted_masked_mean(
        _huber_elementwise(dy_true - dy_pred, delta_der),
        mask1,
        weights=w1,
        axis=-1,
    )

    ddy_pred = dy_pred[..., 1:] - dy_pred[..., :-1]
    w2 = (point_w[..., 2:] + point_w[..., 1:-1] + point_w[..., :-2]) / 3.0

    loss_curv = _weighted_masked_mean(
        _huber_elementwise(ddy_true - ddy_pred, delta_curv),
        mask2,
        weights=w2,
        axis=-1,
    )

    loss_extrema = _weighted_masked_mean(
        _huber_elementwise(err, delta_ext),
        extrema_mask,
        weights=point_w,
        axis=-1,
    )

    loss_corr, _ = _corr_loss(y_true, y_pred, mask)

    total = (
        loss_flux
        + w_detail * loss_detail
        + w_grad * loss_grad
        + w_curv * loss_curv
        + w_extrema * loss_extrema
        + w_corr * loss_corr
    )
    return total


def mae_valid_metric(y_true_packed, y_pred):
    y_true, mask = _unpack_y(y_true_packed)
    y_pred = tf.cast(y_pred, tf.float32)
    per_sample = _masked_mean(tf.abs(y_true - y_pred), mask, axis=-1)
    return tf.reduce_mean(per_sample)


def peak_zone_mae_metric(y_true_packed, y_pred):
    y_true, mask = _unpack_y(y_true_packed)
    y_pred = tf.cast(y_pred, tf.float32)

    _, _, _, _, _, _, point_w, extrema_mask = _structure_maps(
        y_true, mask, smooth_k=41, max_w=10.0
    )

    per_sample = _weighted_masked_mean(
        tf.abs(y_true - y_pred),
        extrema_mask,
        weights=point_w,
        axis=-1,
    )
    return tf.reduce_mean(per_sample)


def mae_grad_valid_metric(y_true_packed, y_pred):
    y_true, mask = _unpack_y(y_true_packed)
    y_pred = tf.cast(y_pred, tf.float32)

    dy_true = y_true[..., 1:] - y_true[..., :-1]
    dy_pred = y_pred[..., 1:] - y_pred[..., :-1]
    mask1 = mask[..., 1:] * mask[..., :-1]

    per_sample = _masked_mean(tf.abs(dy_true - dy_pred), mask1, axis=-1)
    return tf.reduce_mean(per_sample)


def corr_valid_metric(y_true_packed, y_pred):
    y_true, mask = _unpack_y(y_true_packed)
    y_pred = tf.cast(y_pred, tf.float32)
    _, corr = _corr_loss(y_true, y_pred, mask)
    return tf.reduce_mean(corr)


def compile_model():
    model = build_model()

    optimizer = keras.optimizers.AdamW(
        learning_rate=1e-4,
        weight_decay=1e-5,
        beta_1=0.9,
        beta_2=0.99,
        clipnorm=1.0,
    )

    model.compile(
        optimizer=optimizer,
        loss=spectral_loss_v4,
        metrics=[
            mae_valid_metric,
            peak_zone_mae_metric,
            mae_grad_valid_metric,
            corr_valid_metric,
        ],
    )
    return model


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Carico direttamente INDEX_PKL: {INDEX_PKL}", flush=True)
    tr, va, te = load_index()

    tr = normalize_entries(tr)
    va = normalize_entries(va)
    te = normalize_entries(te)

    total_entries = len(tr) + len(va) + len(te)
    print(f"Totale esempi indicizzati: {total_entries}", flush=True)
    print(f"Split già separati → Train: {len(tr)}  Val: {len(va)}  Test: {len(te)}", flush=True)

    first_entries = tr if len(tr) > 0 else (va if len(va) > 0 else te)
    print(f"Chiavi prima entry: {list(first_entries[0].keys())}", flush=True)

    def _sanity(name, E):
        F, miss, empty = sanitize_entries(E)
        if miss or empty:
            print(f"[{name}] rimossi missing={miss} empty={empty} → {len(F)} validi", flush=True)
        else:
            print(f"[{name}] tutti validi → {len(F)}", flush=True)
        return F

    tr = _sanity("train", tr)
    va = _sanity("val", va)
    te = _sanity("test", te)

    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        raise ValueError("Uno tra train/val/test è vuoto dopo la sanitizzazione.")

    print("Smoke test dataset...", flush=True)
    _tmp = make_dataset(tr[:max(8, BATCH_SIZE)], BATCH_SIZE, training=True)
    x, y = next(iter(_tmp.take(1)))
    print("Batch OK:", x.shape, y.shape, flush=True)
    print("Mask valid mean:", tf.reduce_mean(y[..., 1]).numpy(), flush=True)
    print(">> Starting training...", flush=True)

    train_ds = make_dataset(tr, BATCH_SIZE, training=True)
    val_ds = make_dataset(va, BATCH_SIZE, training=False)

    model = compile_model()
    model.summary()

    timestr = time.strftime("%Y%m%d-%H%M%S")

    ckpt_dir = os.path.join(OUTPUT_DIR, "checkpoints", timestr)
    os.makedirs(ckpt_dir, exist_ok=True)

    epoch_ckpt_pattern = os.path.join(
        ckpt_dir,
        "epoch{epoch:04d}-valloss{val_loss:.5f}-valpeak{val_peak_zone_mae_metric:.5f}.keras"
    )

    best_loss_path = os.path.join(OUTPUT_DIR, f"best_loss_{timestr}.keras")
    best_peak_path = os.path.join(OUTPUT_DIR, f"best_peak_{timestr}.keras")
    csv_path = os.path.join(OUTPUT_DIR, f"train_{timestr}.csv")

    cbs = [
        TqdmCallback(verbose=1, tqdm_class=tqdm, file=sys.stdout),

        keras.callbacks.ModelCheckpoint(
            filepath=epoch_ckpt_pattern,
            save_weights_only=False,
            save_best_only=False,
            save_freq="epoch",
            verbose=1,
        ),

        keras.callbacks.ModelCheckpoint(
            filepath=best_loss_path,
            save_weights_only=False,
            save_best_only=True,
            monitor="val_loss",
            mode="min",
            verbose=1,
        ),

        keras.callbacks.ModelCheckpoint(
            filepath=best_peak_path,
            save_weights_only=False,
            save_best_only=True,
            monitor="val_peak_zone_mae_metric",
            mode="min",
            verbose=1,
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.7,
            patience=8,
            min_lr=1e-6,
            cooldown=2,
            min_delta=1e-4,
            verbose=1,
        ),

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=30,
            min_delta=1e-4,
            restore_best_weights=True,
            start_from_epoch=20,
            verbose=1,
        ),

        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(csv_path),
        keras.callbacks.TensorBoard(log_dir=os.path.join(OUTPUT_DIR, "logs", timestr)),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=cbs,
        verbose=0,
    )

    test_ds = make_dataset(te, BATCH_SIZE, training=False)
    results = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", results, flush=True)

    model.save(os.path.join(OUTPUT_DIR, "last.keras"))


if __name__ == "__main__":
    main()