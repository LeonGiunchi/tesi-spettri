# model.py
import sys
sys.setrecursionlimit(10_000)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

from config import IMG_SIZE, N_CHANNELS, N_LOG_LAM


def se_block(x, reduction=16, name=None):
    c = x.shape[-1]
    s = L.GlobalAveragePooling2D(name=None if name is None else name + "_gap")(x)
    s = L.Dense(
        max(c // reduction, 8),
        activation="relu",
        name=None if name is None else name + "_fc1",
    )(s)
    s = L.Dense(
        c,
        activation="sigmoid",
        name=None if name is None else name + "_fc2",
    )(s)
    s = L.Reshape((1, 1, c), name=None if name is None else name + "_reshape")(s)
    return L.Multiply(name=None if name is None else name + "_scale")([x, s])


def bottleneck_se_block(
    x,
    filters,
    stride=1,
    expansion=4,
    reduction=16,
    drop_rate=0.0,
    name=None,
):

    shortcut = x
    in_channels = x.shape[-1]
    bottleneck_channels = filters
    out_channels = filters * expansion

    y = L.Conv2D(
        bottleneck_channels,
        1,
        strides=1,
        padding="same",
        use_bias=False,
        name=None if name is None else name + "_conv1",
    )(x)
    y = L.BatchNormalization(name=None if name is None else name + "_bn1")(y)
    y = L.Activation("gelu", name=None if name is None else name + "_act1")(y)

    y = L.Conv2D(
        bottleneck_channels,
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        name=None if name is None else name + "_conv2",
    )(y)
    y = L.BatchNormalization(name=None if name is None else name + "_bn2")(y)
    y = L.Activation("gelu", name=None if name is None else name + "_act2")(y)

    y = se_block(y, reduction=reduction, name=None if name is None else name + "_se")

    y = L.Conv2D(
        out_channels,
        1,
        strides=1,
        padding="same",
        use_bias=False,
        name=None if name is None else name + "_conv3",
    )(y)
    y = L.BatchNormalization(name=None if name is None else name + "_bn3")(y)

    if drop_rate and drop_rate > 0.0:
        y = L.Dropout(drop_rate, name=None if name is None else name + "_drop")(y)

    if (in_channels is None) or (int(in_channels) != int(out_channels)) or (stride != 1):
        shortcut = L.Conv2D(
            out_channels,
            1,
            strides=stride,
            padding="same",
            use_bias=False,
            name=None if name is None else name + "_proj_conv",
        )(shortcut)
        shortcut = L.BatchNormalization(
            name=None if name is None else name + "_proj_bn"
        )(shortcut)

    y = L.Add(name=None if name is None else name + "_add")([y, shortcut])
    y = L.Activation("gelu", name=None if name is None else name + "_out")(y)
    return y


def build_model():
    inp = L.Input((IMG_SIZE, IMG_SIZE, N_CHANNELS), name="img4")

    x = L.Conv2D(
        96,
        7,
        strides=2,
        padding="same",
        use_bias=False,
        name="stem_conv1",
    )(inp)
    x = L.BatchNormalization(name="stem_bn1")(x)
    x = L.Activation("gelu", name="stem_act1")(x)

    x = L.Conv2D(
        128,
        3,
        strides=1,
        padding="same",
        use_bias=False,
        name="stem_conv2",
    )(x)
    x = L.BatchNormalization(name="stem_bn2")(x)
    x = L.Activation("gelu", name="stem_act2")(x)

    x = L.MaxPooling2D(3, strides=2, padding="same", name="stem_pool")(x)

    stage_filters = [80, 160, 320, 640]
    stage_blocks = [6, 8, 16, 8]      
    stage_drop_max = [0.0, 0.03, 0.08, 0.15]  

    for stage, (filters, blocks, d_max) in enumerate(
        zip(stage_filters, stage_blocks, stage_drop_max), start=1
    ):
        for b in range(blocks):
            block_name = f"stage{stage}_block{b+1}"
            stride = 2 if (stage > 1 and b == 0) else 1

            if d_max > 0:
                drop_rate = d_max * float(b + 1) / float(blocks)
            else:
                drop_rate = 0.0

            x = bottleneck_se_block(
                x,
                filters=filters,
                stride=stride,
                expansion=4,
                reduction=16,
                drop_rate=drop_rate,
                name=block_name,
            )

    x = L.GlobalAveragePooling2D(name="head_gap")(x)

    x = L.Dense(2048, activation="gelu", name="head_dense1")(x)
    x = L.BatchNormalization(name="head_bn1")(x)
    x = L.Dropout(0.35, name="head_drop1")(x)

    x = L.Dense(2048, activation="gelu", name="head_dense2")(x)
    x = L.BatchNormalization(name="head_bn2")(x)
    x = L.Dropout(0.25, name="head_drop2")(x)

    x = L.Dense(N_LOG_LAM, name="head_logits")(x)

    out = L.Activation("linear", dtype="float32", name="y")(x)

    model = keras.Model(inp, out, name="GalaxySpecCNN_ResNetSE_RestFrame")
    return model