from __future__ import annotations

import argparse
import collections
import collections.abc
import sys
from pathlib import Path

import numpy as np


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "U2Fusion"
sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))

from common import (  # noqa: E402
    discover_pairs,
    ensure_same_shape,
    existing_file,
    load_rgb,
    output_path,
    print_progress,
    save_gray,
    write_manifest,
)


DEFAULT_WEIGHTS = UPSTREAM_DIR / "model" / "model.ckpt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official U2Fusion weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def install_legacy_compatibility(device: str):
    if device == "cpu":
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import scipy.misc
    from PIL import Image

    if not hasattr(collections, "Iterable"):
        collections.Iterable = collections.abc.Iterable
    if not hasattr(scipy.misc, "imsave"):
        scipy.misc.imsave = lambda path, array: Image.fromarray(np.asarray(array)).save(path)

    import tensorflow as tensorflow_module

    tf = tensorflow_module.compat.v1
    tf.disable_v2_behavior()
    for name in (
        "Graph",
        "Session",
        "placeholder",
        "variable_scope",
        "trainable_variables",
        "truncated_normal",
        "global_variables_initializer",
        "get_default_graph",
        "RegisterGradient",
    ):
        setattr(tensorflow_module, name, getattr(tf, name))
    tensorflow_module.train = tf.train
    tensorflow_module.nn = tf.nn
    tensorflow_module.image = tf.image
    return tf


def rgb_to_y(image: np.ndarray) -> np.ndarray:
    return 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    checkpoint_prefix = Path(args.weights).expanduser().resolve()
    existing_file(str(checkpoint_prefix) + ".index", "U2Fusion checkpoint index")
    existing_file(
        str(checkpoint_prefix) + ".data-00000-of-00001",
        "U2Fusion checkpoint data",
    )

    tf = install_legacy_compatibility(args.device)
    from model import Model

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    records = []
    with tf.Graph().as_default(), tf.Session(config=config) as session:
        network = Model(BATCH_SIZE=1, INPUT_H=None, INPUT_W=None, is_training=False)
        saver = tf.train.Saver(var_list=tf.trainable_variables())
        session.run(tf.global_variables_initializer())
        saver.restore(session, str(checkpoint_prefix))

        for index, pair in enumerate(pairs, start=1):
            image_a = load_rgb(pair.image_a)
            image_b = load_rgb(pair.image_b)
            ensure_same_shape(image_a, image_b, pair)
            source_a = rgb_to_y(image_a)[None, :, :, None]
            source_b = rgb_to_y(image_b)[None, :, :, None]
            fused = session.run(
                network.generated_img,
                feed_dict={network.SOURCE1: source_a, network.SOURCE2: source_b},
            )[0, :, :, 0]
            maximum = float(fused.max())
            if maximum > 0:
                fused = fused / maximum
            destination = output_path(args.output_dir, pair)
            save_gray(destination, fused)
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(
        args.output_dir,
        "U2Fusion",
        checkpoint_prefix,
        records,
        {"device": args.device, "color_policy": "official_luminance_output"},
    )


if __name__ == "__main__":
    main()
