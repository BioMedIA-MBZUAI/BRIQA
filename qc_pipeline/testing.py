from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from typing import List

import pandas as pd
import torch
from monai.data import DataLoader, Dataset, decollate_batch
from monai.transforms import (
    Activations,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    SpatialPadd,
    ToTensord,
)
from tqdm import tqdm
import monai
from .models import build_model
from .utils import ensure_dir, extract_filenames, get_device, set_seed


EVAL_ROI = (256, 256, 256)


def build_testing_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, help="data directory")
    parser.add_argument("--class_name", type=str, help="class name (e.g. Distortion)")
    parser.add_argument("--model_name", type=str, help="model name (e.g. densenet264)")
    parser.add_argument(
        "--backbone",
        type=str,
        default="DenseNet264",
        help="backbone for axis_densenet264",
    )
    parser.add_argument("--weight_dir", type=str, help="weight directory")
    parser.add_argument("--output_dir", type=str, help="output directory")
    parser.add_argument("--random_seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="explicit device override (e.g. 'cpu', 'cuda:0')",
    )
    return parser


def _create_test_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["img"], reader="nibabelreader"),
            EnsureChannelFirstd(keys=["img"]),
            NormalizeIntensityd(keys=["img"], nonzero=False, channel_wise=True),
            SpatialPadd(keys=["img"], method="symmetric", spatial_size=EVAL_ROI),
            ToTensord(keys=["img"]),
        ]
    )


def _load_images(data_dir: str) -> List[str]:
    images = sorted(glob.glob(os.path.join(data_dir, "*.nii.gz")))
    if not images:
        raise RuntimeError(f"No .nii.gz files found in {data_dir}")
    return images


def run_inference(parsed_args=None):
    parser = build_testing_arg_parser()
    args = parser.parse_args(parsed_args)

    ensure_dir(args.output_dir)
    set_seed(args.random_seed)

    monai.config.print_config()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    device = get_device(args.device)
    logging.info("Using device: %s", device)

    images = _load_images(args.data_dir)
    te_files = [{"img": img} for img in images]

    te_transforms = _create_test_transforms()

    te_ds = Dataset(data=te_files, transform=te_transforms)
    te_loader = DataLoader(
        te_ds,
        batch_size=1,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model, is_axis_model = build_model(
        args.model_name,
        n_classes=3,
        backbone=args.backbone,
    )
    model = model.to(device)
    model.eval()

    weights_path = os.path.join(
        args.weight_dir,
        f"best_metric_model_LISA_LF_{args.class_name}.pth",
    )
    logging.info("Loading model weights from: %s", weights_path)
    state_dict = torch.load(weights_path, map_location=device)

    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", "", 1): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)

    post_pred = Compose([Activations(softmax=True)])

    predictions = []
    with torch.no_grad():
        for te_data in tqdm(te_loader, total=len(te_loader), desc="Inference"):
            te_images = te_data["img"].to(device)
            te_outputs = model(te_images)
            if is_axis_model:
                te_outputs = te_outputs[0]
            predictions.append(te_outputs.squeeze(0))

    y_pred_act = [
        post_pred(tensor).cpu() for tensor in decollate_batch(torch.stack(predictions))
    ]
    pred_labels = torch.stack(y_pred_act).argmax(dim=1).tolist()

    filenames = extract_filenames(images)
    df = pd.DataFrame(
        {"Subject ID": filenames, f"Pred_label_{args.class_name}": pred_labels}
    )
    df = df.sort_values(by=["Subject ID"])

    output_path = os.path.join(
        args.output_dir, f"predicted_output_{args.class_name}.csv"
    )
    df.to_csv(output_path, index=False)
    logging.info("Predictions saved to %s", output_path)

    return df


def main():
    run_inference()


if __name__ == "__main__":
    main()
