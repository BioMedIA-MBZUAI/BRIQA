from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.data import DataLoader, Dataset, decollate_batch
from monai.transforms import (
    Activations,
    AsDiscrete,
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    SpatialPadd,
    ToTensord,
)
from monai.utils.misc import first
from torch.utils.data import Sampler
from torch.utils.tensorboard import SummaryWriter

from .models import build_model
from .transforms import RandRotateByAxisd
from .utils import (
    compute_classification_metrics,
    ensure_dir,
    get_device,
    get_score_head_parameters,
    set_seed,
)
import monai

try:
    import wandb
except ImportError:
    wandb = None


AXIS_LABELS = {"axi": 0, "cor": 1, "sag": 2}
ROI_SIZE = (128, 128, 128)


class RotatingBatchSampler(Sampler[int]):
    """Sampler that enforces 2-1-1 axis composition with epoch-wise rotation."""

    def __init__(self, labels, batch_size: int, seed: int = 0):
        self.labels = labels
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        if self.batch_size != 4:
            raise ValueError("Rotating batch strategy currently supports batch_size=4.")

        class_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            label_arr = np.asarray(label)
            if label_arr.shape[0] < 2:
                raise ValueError("Rotating batch strategy requires axis information in labels.")
            axis_id = int(label_arr[1])
            class_to_indices[axis_id].append(idx)

        for axis_id in (0, 1, 2):
            if not class_to_indices.get(axis_id):
                raise ValueError(f"No samples found for axis {axis_id}; cannot build rotating batches.")

        self.axis_indices = {
            axis_id: indices[:] for axis_id, indices in class_to_indices.items()
        }
        self.axis2_original = self.axis_indices[2][:]
        self._base_length = len(self._build_batches(epoch=0))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self, epoch: int) -> List[int]:
        batches = create_rotating_batches(
            self.axis_indices,
            self.axis2_original,
            self.batch_size,
            epoch,
            seed=self.seed,
        )
        return [idx for batch in batches for idx in batch]

    def __iter__(self):
        indices = self._build_batches(self.epoch)
        self._length = len(indices)
        return iter(indices)

    def __len__(self):
        return getattr(self, "_length", self._base_length)


def create_rotating_batches(
    axis_indices: Dict[int, List[int]],
    axis2_original: List[int],
    batch_size: int,
    epoch: int,
    seed: int,
) -> List[List[int]]:
    rng = random.Random(seed + epoch)

    axis0 = axis_indices[0][:]
    axis1 = axis_indices[1][:]
    axis2_base = axis_indices[2][:]

    offset = (epoch * 2) % len(axis0)
    axis0 = axis0[offset:] + axis0[:offset]

    rng.shuffle(axis1)

    if not axis2_base:
        raise ValueError("Axis 2 has no samples; cannot construct rotating batches.")
    axis2 = axis2_base[:]
    while len(axis2) < len(axis1):
        axis2.append(rng.choice(axis2_original))
    rng.shuffle(axis2)

    if len(axis0) % 2 != 0:
        axis0 = axis0[:-1]

    batches: List[List[int]] = []
    ptr0 = 0
    ptr1 = 0
    ptr2 = 0

    while ptr0 + 1 < len(axis0) and ptr1 < len(axis1) and ptr2 < len(axis2):
        c0_1 = axis0[ptr0]
        c1 = axis1[ptr1]
        c2 = axis2[ptr2]
        c0_2 = axis0[ptr0 + 1]

        ptr0 += 2
        ptr1 += 1
        ptr2 += 1

        batch = [c0_1, c1, c2, c0_2]
        rng.shuffle(batch)
        batches.append(batch)

    if not batches:
        raise ValueError("Unable to construct any rotating batches; check class distribution.")

    logging.info("Created %d rotating batches (epoch %d)", len(batches), epoch)
    return batches


def build_training_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, help="data directory")
    parser.add_argument("--train_csv", type=str, help="split csv file for train")
    parser.add_argument("--val_csv", type=str, help="split csv file for validation")
    parser.add_argument("--class_name", type=str, help="class name (e.g. Distortion)")
    parser.add_argument("--rotate", type=int, default=180, help="rotate degree")
    parser.add_argument("--n_epoch", type=int, help="the number of epoch")
    parser.add_argument("--batch_size", type=int, help="batch size")
    parser.add_argument(
        "--model_name", type=str, help="model name (e.g. densenet264, axis_densenet264)"
    )
    parser.add_argument("--output_dir", type=str, help="output directory")
    parser.add_argument("--random_seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--use_augmented_data",
        action="store_true",
        help="use augmented data",
    )
    parser.add_argument(
        "--use_pretrained_weights",
        action="store_true",
        help="use pretrained MedicalNet weights",
    )
    parser.add_argument("--use_wandb", action="store_true", help="use wandb")
    parser.add_argument(
        "--backbone",
        type=str,
        default="DenseNet264",
        help="DenseNet264 , DenseNet169 , ..",
    )
    parser.add_argument("--data_aug_option", type=str, default="balanced")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="explicit device override (e.g. 'cpu', 'cuda:0')",
    )
    parser.add_argument(
        "--batch_strategy",
        type=str,
        default="standard",
        choices=("standard", "rotating"),
        help="batch sampling strategy",
    )
    return parser


def _parse_axis_label(filename: str) -> int:
    base = os.path.basename(filename)
    stem = base.split(".")[0]
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Axis label could not be parsed from filename: {filename}")
    axis_key = parts[3]
    if axis_key not in AXIS_LABELS:
        raise ValueError(f"Axis key {axis_key} not recognised for filename {filename}")
    return AXIS_LABELS[axis_key]


def _build_file_entries(
    df: pd.DataFrame, data_dir: str, class_name: str, model_name: str
) -> List[Dict[str, object]]:
    files = []
    for _, row in df.iterrows():
        subj_name = row["filename"]
        img_path = os.path.join(data_dir, subj_name)
        if not os.path.exists(img_path):
            logging.warning("Image path %s does not exist; skipping.", img_path)
            continue

        if model_name == "axis_densenet264":
            try:
                axis_label = _parse_axis_label(subj_name)
            except ValueError as exc:
                logging.warning("%s Skipping sample.", exc)
                continue
            label = np.array([row[class_name], axis_label])
        else:
            label = row[class_name]

        files.append({"img": img_path, "label": label})
    return files


def _create_transforms(rotate: int) -> Compose:
    return Compose(
        [
            LoadImaged(keys=["img"], reader="nibabelreader"),
            EnsureChannelFirstd(keys=["img"]),
            NormalizeIntensityd(keys=["img"], nonzero=False, channel_wise=True),
            CenterSpatialCropd(keys=["img"], roi_size=ROI_SIZE),
            SpatialPadd(keys=["img"], method="symmetric", spatial_size=ROI_SIZE),
            RandRotateByAxisd(keys=["img"], degrees=rotate, prob=0.5, keep_size=True),
            ToTensord(keys=["img"]),
        ]
    )


def _create_val_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["img"], reader="nibabelreader"),
            EnsureChannelFirstd(keys=["img"]),
            NormalizeIntensityd(keys=["img"], nonzero=False, channel_wise=True),
            CenterSpatialCropd(keys=["img"], roi_size=ROI_SIZE),
            SpatialPadd(keys=["img"], method="symmetric", spatial_size=ROI_SIZE),
            ToTensord(keys=["img"]),
        ]
    )


def _prepare_dataloaders(args, is_axis_model: bool):
    train_df = pd.read_csv(args.train_csv)
    if not args.use_augmented_data and "Augmented" in train_df.columns:
        train_df = train_df[train_df["Augmented"] == False]  # noqa: E712

    val_df = pd.read_csv(args.val_csv)

    train_files = _build_file_entries(
        train_df, args.data_dir, args.class_name, args.model_name
    )
    val_files = _build_file_entries(
        val_df, args.data_dir, args.class_name, args.model_name
    )

    logging.info("Num Training samples: %d", len(train_files))
    logging.info("Num Validation samples: %d", len(val_files))

    if not train_files:
        raise RuntimeError(
            "No training samples available. Check the CSV paths and filters."
        )

    train_transforms = _create_transforms(args.rotate)
    val_transforms = _create_val_transforms()

    train_ds = Dataset(data=train_files, transform=train_transforms)
    val_ds = Dataset(data=val_files, transform=val_transforms)

    check_loader = DataLoader(
        train_ds,
        batch_size=2,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    check_data = first(check_loader)
    if check_data is None:
        raise RuntimeError("Training loader is empty after preprocessing.")

    sampler = None
    if args.batch_strategy == "rotating":
        if not is_axis_model:
            raise ValueError("Rotating batch strategy requires the axis_densenet264 model.")
        logging.info("Applying rotating batch strategy (2-1-1 axis balance).")
        batch_labels = [sample["label"] for sample in train_files]
        sampler = RotatingBatchSampler(batch_labels, args.batch_size, seed=args.random_seed)

    train_loader_kwargs = dict(
        dataset=train_ds,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    if sampler is not None:
        train_loader_kwargs["sampler"] = sampler
    else:
        train_loader_kwargs["shuffle"] = True

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader


def _compute_grad_norms(
    model: nn.Module, outputs_score, labels, loss_fn, n_classes: int
):
    grad_norms: Dict[int, float] = {}
    for cls in range(n_classes):
        class_mask = labels == cls
        if int(class_mask.sum().item()) == 0:
            continue
        model.zero_grad(set_to_none=True)
        class_loss = loss_fn(outputs_score[class_mask], labels[class_mask])
        class_loss.backward(retain_graph=True)
        grad_norm = 0.0
        for param in get_score_head_parameters(model):
            if param.grad is not None:
                grad_norm += float(param.grad.norm().item())
        grad_norms[cls] = grad_norm
    model.zero_grad(set_to_none=True)
    return grad_norms


def run_training(parsed_args=None):
    parser = build_training_arg_parser()
    args = parser.parse_args(parsed_args)

    if args.use_wandb and wandb is None:
        raise ImportError("wandb is not installed but --use_wandb was specified.")

    ensure_dir(args.output_dir)
    set_seed(args.random_seed)

    monai.config.print_config()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if args.use_wandb:
        wandb.init(
            project="unbdalanced_target",
            mode="offline",
            name=f"rotation_0_balanced_{args.backbone}_{args.class_name}",
            config={
                "class_name": args.class_name,
                "rotate": args.rotate,
                "n_epoch": args.n_epoch,
                "batch_size": args.batch_size,
                "use_augmented_data": args.use_augmented_data,
                "backbone": args.backbone,
                "use_pretrained_weights": args.use_pretrained_weights,
            },
        )

    device = get_device(args.device)
    logging.info("Using device: %s", device)

    train_loader, val_loader = _prepare_dataloaders(
        args, args.model_name == "axis_densenet264"
    )

    model, is_axis_model = build_model(
        args.model_name,
        n_classes=3,
        backbone=args.backbone,
    )

    if torch.cuda.device_count() > 1 and device.type == "cuda":
        logging.info("Using %d GPUs", torch.cuda.device_count())
        model = nn.DataParallel(model)

    model = model.to(device)

    loss_function_cls = nn.CrossEntropyLoss()
    loss_function_axis = nn.CrossEntropyLoss() if is_axis_model else None
    optimizer = torch.optim.Adam(model.parameters(), 1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epoch
    )

    cumulative_grads = {0: 1e-6, 1: 1e-6, 2: 1e-6}
    val_interval = 1
    best_metric = float("-inf")
    best_metric_acc_value = float("-inf")
    best_metric_epoch = -1
    best_metrics = None

    writer = SummaryWriter(args.output_dir)

    epoch_loss_values: List[float] = []
    epoch_loss_cls_values: List[float] = []
    epoch_loss_axis_values: List[float] = []
    metric_values: List[float] = []

    post_pred = Compose([Activations(softmax=True)])
    post_label = Compose([AsDiscrete(to_onehot=3)])

    start_time = time.time()

    for epoch in range(args.n_epoch):
        print("-" * 10)
        print(f"epoch {epoch + 1}/{args.n_epoch}")
        model.train()
        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        epoch_loss = 0.0
        epoch_loss_cls = 0.0
        epoch_loss_axis = 0.0
        grad_norms = {}
        alpha = {}

        for batch_data in train_loader:
            inputs = batch_data["img"].to(device)
            labels = batch_data["label"].to(device)
            optimizer.zero_grad(set_to_none=True)

            if is_axis_model:
                outputs_score, outputs_axis, _ = model(inputs)
                class_labels = labels[:, 0]
                axis_labels = labels[:, 1]

                grad_norms = _compute_grad_norms(
                    model,
                    outputs_score,
                    class_labels,
                    loss_function_cls,
                    n_classes=3,
                )

                for cls, grad_norm in grad_norms.items():
                    cumulative_grads[cls] += grad_norm

                if grad_norms:
                    min_phi = min(cumulative_grads.values())
                    alpha = {cls: min_phi / cumulative_grads[cls] for cls in grad_norms}
                    loss_cls = 0.0
                    for cls, weight in alpha.items():
                        class_mask = class_labels == cls
                        if int(class_mask.sum().item()) == 0:
                            continue
                        loss_cls = loss_cls + weight * loss_function_cls(
                            outputs_score[class_mask],
                            class_labels[class_mask],
                        )
                else:
                    alpha = {}
                    loss_cls = loss_function_cls(outputs_score, class_labels)

                loss_axis = (
                    loss_function_axis(outputs_axis, axis_labels)
                    if loss_function_axis
                    else 0.0
                )
                loss = loss_cls + loss_axis
            else:
                outputs = model(inputs)
                loss_cls = loss_function_cls(outputs, labels)
                loss = loss_cls
                loss_axis = 0.0

            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_loss_cls += float(
                loss_cls.item() if isinstance(loss_cls, torch.Tensor) else loss_cls
            )
            if is_axis_model and isinstance(loss_axis, torch.Tensor):
                epoch_loss_axis += float(loss_axis.item())

        lr_scheduler.step()

        num_steps = max(len(train_loader), 1)
        epoch_loss /= num_steps
        epoch_loss_cls /= num_steps
        if is_axis_model:
            epoch_loss_axis /= num_steps

        epoch_loss_values.append(epoch_loss)
        epoch_loss_cls_values.append(epoch_loss_cls)
        if is_axis_model:
            epoch_loss_axis_values.append(epoch_loss_axis)

        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        print(f"epoch {epoch + 1} average loss_cls: {epoch_loss_cls:.4f}")
        if is_axis_model:
            print(f"epoch {epoch + 1} average loss_axis: {epoch_loss_axis:.4f}")

        if args.use_wandb:
            log_payload = {
                "epoch": epoch + 1,
                "train/loss_total": epoch_loss,
                "train/loss_cls": epoch_loss_cls,
            }
            if is_axis_model:
                log_payload["train/loss_axis"] = epoch_loss_axis
                log_payload.update(
                    {
                        f"train/grad_norm_class_{cls}": grad_norms.get(cls, 0.0)
                        for cls in range(3)
                    }
                )
                log_payload.update(
                    {
                        f"train/alpha_class_{cls}": alpha.get(cls, 0.0)
                        for cls in range(3)
                    }
                )
            wandb.log(log_payload)

        if (epoch + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                y_pred = torch.tensor([], dtype=torch.float32, device=device)
                y_true = torch.tensor([], dtype=torch.long, device=device)
                for val_data in val_loader:
                    val_images = val_data["img"].to(device)
                    val_labels = val_data["label"].to(device)
                    val_outputs = model(val_images)
                    if is_axis_model:
                        val_labels = val_labels[:, 0]
                        val_outputs = val_outputs[0]

                    y_pred = torch.cat([y_pred, val_outputs], dim=0)
                    y_true = torch.cat([y_true, val_labels], dim=0)

                y_onehot = [
                    post_label(i) for i in decollate_batch(y_true, detach=False)
                ]
                y_pred_act = [post_pred(i) for i in decollate_batch(y_pred)]

                metrics_dict = compute_classification_metrics(y_pred_act, y_onehot)
                metric_values.append(metrics_dict["f1_weighted"])

                if args.use_wandb:
                    wandb.log(
                        {
                            "epoch": epoch + 1,
                            **{f"val/{k}": v for k, v in metrics_dict.items()},
                        }
                    )

                if metrics_dict["f1_macro"] >= best_metric:
                    best_metric = metrics_dict["f1_macro"]
                    best_metric_acc_value = metrics_dict["accuracy"]
                    best_metric_epoch = epoch + 1
                    best_metrics = metrics_dict
                    torch.save(
                        model.state_dict(),
                        os.path.join(
                            args.output_dir,
                            f"best_metric_model_LISA_LF_{args.class_name}.pth",
                        ),
                    )
                    print("saved new best metric model")

                print(
                    "current epoch: {} current F1-macro: {:.4f} best F1-macro: {:.4f} at epoch {}".format(
                        epoch + 1,
                        metrics_dict["f1_macro"],
                        best_metric,
                        best_metric_epoch,
                    )
                )

        np.save(
            os.path.join(args.output_dir, f"loss_tr_{args.class_name}.npy"),
            epoch_loss_values,
        )
        np.save(
            os.path.join(args.output_dir, f"val_mean_{args.class_name}.npy"),
            metric_values,
        )

    elapsed_time = time.time() - start_time
    elapsed_hours = int(elapsed_time // 3600)
    elapsed_minutes = int((elapsed_time % 3600) // 60)
    elapsed_seconds = int(elapsed_time % 60)
    print(
        f"Total training time: {elapsed_hours}h {elapsed_minutes}m {elapsed_seconds}s"
    )

    writer.close()

    if best_metrics is None:
        best_metrics = {
            "f1_macro": float("nan"),
            "f1_weighted": float("nan"),
            "accuracy": float("nan"),
        }

    results_path = os.path.join(args.output_dir, f"best_results_{args.class_name}.txt")
    with open(results_path, "w") as handle:
        handle.write(f"Best F1-macro: {best_metrics['f1_macro']:.4f}\n")
        handle.write(
            f"Best F1-weighted: {best_metrics.get('f1_weighted', float('nan')):.4f}\n"
        )
        handle.write(f"Best Accuracy: {best_metric_acc_value:.4f}\n")
        handle.write(f"Achieved at epoch: {best_metric_epoch}\n")

    if args.use_wandb:
        wandb.finish()

    return {
        "best_metric": best_metric,
        "best_metric_epoch": best_metric_epoch,
        "best_metrics": best_metrics,
    }


def main():
    run_training()


if __name__ == "__main__":
    main()
