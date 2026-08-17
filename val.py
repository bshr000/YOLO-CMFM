import argparse
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Validate YOLO-CMFM on a visible-SAR dataset.")
    parser.add_argument("--weights", default=str(ROOT / "weights/best.pt"), help="Trained model weights path.")
    parser.add_argument("--data", default=str(ROOT / "data/OGSOD.yaml"), help="Dataset YAML path.")
    parser.add_argument("--device", default="0", help="CUDA device such as 0 or 0,1; use cpu for CPU validation.")
    parser.add_argument("--split", default="val", help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--project", default=str(ROOT / "runs/val"), help="Directory in which to save validation results.")
    parser.add_argument("--name", default="yolo-cmfm", help="Validation experiment name.")
    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.val(
        data=args.data,
        device=args.device,
        split=args.split,
        project=args.project,
        name=args.name,
        imgsz=args.imgsz,
        batch=args.batch,
        use_simotm="RGBT",
        channels=4,
        save_json=True,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
