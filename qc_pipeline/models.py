from __future__ import annotations

from typing import Iterable, Tuple

import torch.nn as nn
import monai.networks.nets as nets

try:
    from mednext.nnunet_mednext import create_mednext_v1
except ImportError:  # pragma: no cover - optional dependency
    create_mednext_v1 = None


class AxisDenseNet264(nn.Module):
    def __init__(
        self, spatial_dims: int, in_channels: int, out_channels: int, backbone: str
    ) -> None:
        super().__init__()
        self.backbone = backbone

        if backbone == "DenseNet264":
            self.base_model = nets.DenseNet264(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels,
            )
            in_features = 2688
            self.extract_features = self.base_model.features
        elif backbone == "DenseNet169":
            self.base_model = nets.DenseNet169(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels,
            )
            in_features = 1664
            self.extract_features = self.base_model.features
        elif backbone == "Resnet18":
            model = nets.resnet18(
                spatial_dims=spatial_dims,
                n_input_channels=in_channels,
                num_classes=out_channels,
                pretrained=False,
            )
            in_features = 512
            self.base_model = nn.Sequential(*list(model.children())[:-1])
            self.extract_features = self.base_model
        elif backbone == "Resnet50":
            model = nets.resnet50(
                spatial_dims=spatial_dims,
                n_input_channels=in_channels,
                num_classes=out_channels,
                pretrained=False,
            )
            in_features = 2048
            self.base_model = nn.Sequential(*list(model.children())[:-1])
            self.extract_features = self.base_model
        elif backbone == "Resnet101":
            model = nets.resnet101(
                spatial_dims=spatial_dims,
                n_input_channels=in_channels,
                num_classes=out_channels,
                pretrained=False,
            )
            in_features = 2048
            self.base_model = nn.Sequential(*list(model.children())[:-1])
            self.extract_features = self.base_model
        elif backbone == "MedNext":
            if create_mednext_v1 is None:
                raise ImportError("mednext is required for the MedNext backbone.")
            self.extract_features = create_mednext_v1(
                num_input_channels=1,
                num_classes=10,
                model_id="B",
                kernel_size=3,
                deep_supervision=False,
            )
            in_features = 512
        elif backbone == "MedNextS":
            if create_mednext_v1 is None:
                raise ImportError("mednext is required for the MedNextS backbone.")
            self.extract_features = create_mednext_v1(
                num_input_channels=1,
                num_classes=10,
                model_id="S",
                kernel_size=3,
                deep_supervision=False,
            )
            in_features = 512
        elif backbone == "Resnet10":
            model = nets.resnet10(
                spatial_dims=spatial_dims,
                n_input_channels=in_channels,
                num_classes=out_channels,
                pretrained=False,
            )
            in_features = 512
            self.base_model = nn.Sequential(*list(model.children())[:-1])
            self.extract_features = self.base_model
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.post_process = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(output_size=1),
            nn.Flatten(start_dim=1),
        )

        self.score_cls_head = nn.Linear(in_features, out_channels)
        self.axis_cls_head = nn.Linear(in_features, 3)

    def forward(self, x):
        features = self.extract_features(x)
        features = self.post_process(features)
        score_cls = self.score_cls_head(features)
        axis_cls = self.axis_cls_head(features)
        return score_cls, axis_cls, features

    def score_head_parameters(self) -> Iterable[nn.Parameter]:
        return self.score_cls_head.parameters()


def build_model(
    model_name: str,
    n_classes: int,
    backbone: str = "DenseNet264",
    spatial_dims: int = 3,
    in_channels: int = 1,
) -> Tuple[nn.Module, bool]:
    """Return the requested model and a flag indicating if axis supervision is expected."""
    if model_name == "densenet264":
        model = nets.DenseNet264(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=n_classes,
        )
        return model, False

    if model_name == "axis_densenet264":
        model = AxisDenseNet264(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=n_classes,
            backbone=backbone,
        )
        return model, True

    raise ValueError(f"Unsupported model name: {model_name}")
