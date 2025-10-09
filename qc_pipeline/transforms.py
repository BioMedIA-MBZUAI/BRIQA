from monai.transforms import RandRotated, Transform
import numpy as np


class RandRotateByAxisd(Transform):
    """Rotate the volume around the axis indicated by the label."""

    def __init__(
        self, keys, degrees: int = 15, prob: float = 0.5, keep_size: bool = True
    ):
        self.keys = keys
        self.degrees = degrees
        self.prob = prob
        self.keep_size = keep_size

    def __call__(self, data):
        if self.degrees == 0:
            return data

        label = data["label"]

        if (
            isinstance(label, np.ndarray)
            and label[-1] == 2
            or isinstance(label, (np.int64, int))
            and label == 2
        ):
            range_x = np.deg2rad(self.degrees)
            range_y = 0
            range_z = 0
        elif (
            isinstance(label, np.ndarray)
            and label[-1] == 1
            or isinstance(label, (np.int64, int))
            and label == 1
        ):
            range_x = 0
            range_y = np.deg2rad(self.degrees)
            range_z = 0
        elif (
            isinstance(label, np.ndarray)
            and label[-1] == 0
            or isinstance(label, (np.int64, int))
            and label == 0
        ):
            range_x = 0
            range_y = 0
            range_z = np.deg2rad(self.degrees)
        else:
            raise ValueError("Axis information is missing from the label.")

        rotation_transform = RandRotated(
            keys=self.keys,
            range_x=range_x,
            range_y=range_y,
            range_z=range_z,
            prob=self.prob,
            keep_size=self.keep_size,
        )
        return rotation_transform(data)
