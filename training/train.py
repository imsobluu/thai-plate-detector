"""Rebuild one detector on CUDA from CMU Thailand License Plates v1."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from PIL import Image
from ultralytics import YOLO, settings


class Reader(CalibrationDataReader):
    def __init__(self, root, side):
        self.images = iter(sorted((root / "train/images").glob("*.jpg")))
        self.side = side

    def get_next(self):
        path = next(self.images, None)
        if path is None:
            return None
        with Image.open(path) as src:
            im = src.convert("RGB").resize(
                (self.side, self.side), Image.Resampling.BILINEAR
            )
        x = np.ascontiguousarray(
            np.asarray(im).transpose(2, 0, 1)[None], dtype=np.float32
        )
        return {"images": x * np.float32(1 / 255)}


def normalize(line):
    category, *v = map(float, line.split())
    if category != 0 or len(v) < 4 or len(v) % 2 or not all(0 <= x <= 1 for x in v):
        raise ValueError("Invalid label")
    if len(v) == 4:
        return line
    x, y = v[::2], v[1::2]
    return f"0 {(min(x) + max(x)) / 2} {(min(y) + max(y)) / 2} {max(x) - min(x)} {max(y) - min(y)}"


def prepare(archive, root):
    with zipfile.ZipFile(archive) as z:
        for part, split, count in [("train", "train", 141), ("valid", "val", 52)]:
            names = sorted(
                n
                for n in z.namelist()
                if n.startswith(part + "/images/") and n.endswith(".jpg")
            )
            if len(names) != count:
                raise ValueError("Unexpected CMU v1 split size")
            for d in ("images", "labels"):
                (root / split / d).mkdir(parents=True)
            for i, n in enumerate(names):
                raw = z.read(n)
                with Image.open(io.BytesIO(raw)) as im:
                    if im.size != (640, 640):
                        raise ValueError("Expected 640px square images")
                labels = (
                    z.read(n.replace("/images/", "/labels/")[:-4] + ".txt")
                    .decode()
                    .splitlines()
                )
                (root / split / "images" / f"{i:04}.jpg").write_bytes(raw)
                (root / split / "labels" / f"{i:04}.txt").write_text(
                    "\n".join(normalize(l) for l in labels if l.strip())
                )
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "train/images",
                "val": "val/images",
                "names": ["plate"],
            }
        )
    )


def train(archive, base, side, root):
    if (
        hashlib.sha256(base.read_bytes()).hexdigest()
        != "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
    ):
        raise ValueError("Unexpected pretrained checkpoint")
    root.mkdir(parents=True, exist_ok=False)
    prepare(archive, root)
    settings.update(
        {
            k: False
            for k in (
                "wandb",
                "mlflow",
                "comet",
                "hub",
                "clearml",
                "neptune",
                "raytune",
                "dvc",
            )
            if k in settings
        }
    )
    YOLO(str(base)).train(
        data=str(root / "data.yaml"),
        imgsz=side,
        batch=16,
        epochs=15,
        patience=5,
        project=str(root),
        name="fit",
        device=0,
        workers=2,
        pretrained=True,
        amp=False,
        seed=17,
        plots=False,
        cache=False,
        save=True,
        fliplr=0,
        flipud=0,
        mosaic=0,
        close_mosaic=0,
        optimizer="AdamW",
        lr0=0.001,
        verbose=False,
    )
    trained = YOLO(str(root / "fit/weights/best.pt"))
    fp = trained.export(
        format="onnx",
        imgsz=side,
        opset=17,
        simplify=False,
        dynamic=False,
        half=False,
        nms=False,
        batch=1,
        device="cpu",
    )
    prep = str(root / "prepared.onnx")
    quant_pre_process(str(fp), prep, skip_optimization=True, skip_symbolic_shape=True)
    dest = str(root / "detector-int8.onnx")
    quantize_static(
        prep,
        dest,
        Reader(root, side),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=["/model.22/dfl/conv/Conv"],
        extra_options={"WeightSymmetric": True},
    )
    onnx.checker.check_model(dest, full_check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("size", type=int, choices=(256, 320))
    args = p.parse_args()
    train(args.archive, args.base, args.size, Path("runs").resolve() / str(args.size))
