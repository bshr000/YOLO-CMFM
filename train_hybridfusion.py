import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args():
    """Parse command-line arguments for YOLO-CMFM training."""
    parser = argparse.ArgumentParser(description="Train YOLO-CMFM on a visible-SAR dataset.")
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "multimodels" / "11s-hybridfusion-CMFM_lega_cross_gate2.yaml",
        help="Model YAML configuration path.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "OGSOD.yaml",
        help="Dataset YAML configuration path.",
    )
    parser.add_argument("--device", default="0", help="CUDA device such as 0 or 0,1; use cpu for CPU training.")
    parser.add_argument("--epochs", type=int, default=400, help="Number of training epochs.")
    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        project="runs/train",
        name=f"yolo11s-hybridfusion-CMFM-{args.epochs}",
        device=args.device,
        cache=False,
        imgsz=640,
        epochs=args.epochs,
        batch=16,
        close_mosaic=10,
        workers=2,
        optimizer="SGD",
        use_simotm="RGBT",
        channels=4,
    )


if __name__ == "__main__":
    main()
