"""The camera's side of a mapping run's bag (sensor/bag.py reads the file): the
images, the camera's intrinsics and the static transforms that place it on
the robot. Three message types:

    sensor_msgs/CompressedImage      std_msgs/Header header; string format; uint8[] data
    sensor_msgs/CameraInfo           header; uint32 height, width; string distortion_model;
                                     float64[] d; float64[9] k, r; float64[12] p;
                                     uint32 binning_x, binning_y; RegionOfInterest roi
    tf2_msgs/TFMessage               TransformStamped[]: header; string child_frame_id;
                                     Vector3 translation; Quaternion rotation (x y z w)

What the G23's bag says (rec_20261027_031456, 2026-10-28): the feeder
publishes 1280 x 720 JPEG at ~28 Hz, stamped ~20 ms before the bag received
it; `camera_info` once, latched, with the `equidistant` (fisheye) model and
four coefficients; `/tf_static` once, with lidar_top -> camera_optical_frame
(the URDF's camera_optical_joint) and lidar_top -> lidar_top_imu (Point-LIO's
body frame, t_il).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from syncai_sim.sensor.bag import CdrReader, iter_messages

IMAGE_TOPIC = "/robot01/image_raw/compressed"
CAMERA_INFO_TOPIC = "/robot01/camera_info"
TF_STATIC_TOPIC = "/tf_static"


@dataclass
class ImageFrame:
    stamp_s: float  # header.stamp, the exposure's time
    frame_id: str
    format: str  # "jpeg" on the G23
    data: bytes  # the encoded image as published


@dataclass
class CameraModel:
    width: int
    height: int
    model: str  # distortion_model: "equidistant" (fisheye) or "plumb_bob"
    k: np.ndarray  # (3, 3)
    d: np.ndarray  # the coefficients, (4,) for equidistant
    frame_id: str


@dataclass
class StaticTransform:
    parent: str
    child: str
    t: np.ndarray  # (3,) the child's origin in the parent, m
    q: np.ndarray  # (4,) w x y z, the child's axes in the parent


def parse_compressed_image(blob: bytes) -> ImageFrame:
    r = CdrReader(blob)
    stamp, frame_id = r.header()
    fmt = r.string()
    n = r.u32()
    return ImageFrame(stamp_s=stamp, frame_id=frame_id, format=fmt, data=r.raw(n))


def parse_camera_info(blob: bytes) -> CameraModel:
    r = CdrReader(blob)
    _, frame_id = r.header()
    height, width = r.u32(), r.u32()
    model = r.string()
    d = r.f64s(r.u32())
    k = r.f64s(9).reshape(3, 3)
    return CameraModel(width=width, height=height, model=model, k=k, d=d, frame_id=frame_id)


def parse_tf_message(blob: bytes) -> list[StaticTransform]:
    r = CdrReader(blob)
    out = []
    for _ in range(r.u32()):
        _, parent = r.header()
        child = r.string()
        t = r.f64s(3)
        x, y, z, w = r.f64s(4)
        out.append(StaticTransform(parent=parent, child=child, t=t, q=np.array([w, x, y, z])))
    return out


def iter_images(bag: str, topic: str = IMAGE_TOPIC, every: int = 1):
    """Yield every `every`-th ImageFrame of `topic`, in time order."""
    for k, (_, blob) in enumerate(iter_messages(bag, topic)):
        if k % every == 0:
            yield parse_compressed_image(blob)


def read_camera_info(bag: str, topic: str = CAMERA_INFO_TOPIC) -> CameraModel:
    for _, blob in iter_messages(bag, topic):
        return parse_camera_info(blob)
    raise ValueError(f"no {topic} in {bag}")


def read_static_transforms(bag: str, topic: str = TF_STATIC_TOPIC) -> list[StaticTransform]:
    """Every transform of the bag's /tf_static messages (one per publisher)."""
    out: list[StaticTransform] = []
    for _, blob in iter_messages(bag, topic):
        out.extend(parse_tf_message(blob))
    return out


def find_transform(transforms: list[StaticTransform], parent: str, child: str) -> StaticTransform:
    """The transform whose frames end with `parent` / `child` (the robot_id
    prefix, robot01/lidar_top, is the bag's; the URDF's names are what the
    caller knows)."""
    for tf in transforms:
        if tf.parent.split("/")[-1] == parent and tf.child.split("/")[-1] == child:
            return tf
    raise ValueError(f"no static transform {parent} -> {child} in the bag")


def rotation_matrices(q: np.ndarray) -> np.ndarray:
    """(N, 3, 3) of quaternions (N, 4) w x y z, normalised here: each takes a
    vector in the child's axes to the parent's."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=1)


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    """(3, 3) of one quaternion (w x y z)."""
    return rotation_matrices(q[None])[0]


def decode_image(frame: ImageFrame) -> np.ndarray:
    """(H, W, 3) uint8 RGB of a JPEG / PNG frame (Pillow)."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(frame.data)) as im:
        return np.asarray(im.convert("RGB"))
