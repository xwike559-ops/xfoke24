from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


BASELINES_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = BASELINES_DIR / "official" / "DenseFuse"
sys.path.insert(0, str(BASELINES_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))

from common import (  # noqa: E402
    discover_pairs,
    ensure_same_shape,
    existing_file,
    load_gray,
    load_rgb,
    output_path,
    print_progress,
    save_gray,
    save_rgb,
    write_manifest,
)


DEFAULT_WEIGHTS = (
    UPSTREAM_DIR
    / "models"
    / "densefuse_gray"
    / "densefuse_model_bs2_epoch4_all_weight_1e2.ckpt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference with official DenseFuse weights.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--strategy", choices=("addition", "l1"), default="addition")
    parser.add_argument("--color", action="store_true", help="Fuse RGB channels independently.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def tensorflow_v1(device: str):
    if device == "cpu":
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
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
    ):
        setattr(tensorflow_module, name, getattr(tf, name))
    tensorflow_module.train = tf.train
    return tf


def fuse_l1(feature_a: np.ndarray, feature_b: np.ndarray) -> np.ndarray:
    activity_a = np.abs(feature_a).sum(axis=3).sum(axis=0)
    activity_b = np.abs(feature_b).sum(axis=3).sum(axis=0)
    denominator = activity_a + activity_b + 1e-12
    weight_a = activity_a / denominator
    weight_b = activity_b / denominator
    return weight_a[None, :, :, None] * feature_a + weight_b[None, :, :, None] * feature_b


def main() -> None:
    args = parse_args()
    pairs = discover_pairs(args.input_dir)
    checkpoint_prefix = Path(args.weights).expanduser().resolve()
    existing_file(str(checkpoint_prefix) + ".index", "DenseFuse checkpoint index")
    existing_file(
        str(checkpoint_prefix) + ".data-00000-of-00001",
        "DenseFuse checkpoint data",
    )

    tf = tensorflow_v1(args.device)
    from densefuse_net import DenseFuseNet

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    records = []
    with tf.Graph().as_default(), tf.Session(config=config) as session:
        source_a = tf.placeholder(tf.float32, shape=(1, None, None, 1), name="source_a")
        source_b = tf.placeholder(tf.float32, shape=(1, None, None, 1), name="source_b")
        network = DenseFuseNet(model_pre_path=None)
        encoded_a = network.transform_encoder(source_a)
        encoded_b = network.transform_encoder(source_b)
        fused_feature = tf.placeholder(tf.float32, shape=(1, None, None, 64), name="fused_feature")
        decoded = network.transform_decoder(fused_feature)
        saver = tf.train.Saver()
        saver.restore(session, str(checkpoint_prefix))

        for index, pair in enumerate(pairs, start=1):
            if args.color:
                image_a = load_rgb(pair.image_a)
                image_b = load_rgb(pair.image_b)
            else:
                image_a = load_gray(pair.image_a)[:, :, None]
                image_b = load_gray(pair.image_b)[:, :, None]
            ensure_same_shape(image_a, image_b, pair)

            output_channels = []
            for channel in range(image_a.shape[2]):
                channel_a = image_a[:, :, channel][None, :, :, None] * 255.0
                channel_b = image_b[:, :, channel][None, :, :, None] * 255.0
                features_a, features_b = session.run(
                    (encoded_a, encoded_b),
                    feed_dict={source_a: channel_a, source_b: channel_b},
                )
                if args.strategy == "addition":
                    features = features_a + features_b
                else:
                    features = fuse_l1(features_a, features_b)
                output = session.run(decoded, feed_dict={fused_feature: features})
                output_channels.append(output[0, :, :, 0] / 255.0)

            fused = np.stack(output_channels, axis=2)
            destination = output_path(args.output_dir, pair)
            if args.color:
                save_rgb(destination, fused)
            else:
                save_gray(destination, fused[:, :, 0])
            records.append((pair, destination))
            print_progress(index, len(pairs), pair, destination)

    write_manifest(
        args.output_dir,
        "DenseFuse",
        checkpoint_prefix,
        records,
        {"strategy": args.strategy, "color": args.color, "device": args.device},
    )


if __name__ == "__main__":
    main()
