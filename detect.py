import argparse
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO-CMFM inference on visible-SAR data.")
    parser.add_argument("--weights", default=str(ROOT / "weights/best.pt"), help="Model weights or model YAML path.")
    parser.add_argument("--source", default=str(ROOT / "datasets/OGSOD/val.txt"), help="Image, directory, or image-list path.")
    parser.add_argument("--device", default="0", help="CUDA device such as 0 or 0,1; use cpu for CPU inference.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--project", default=str(ROOT / "runs/detect"), help="Directory in which to save inference results.")
    parser.add_argument("--name", default="exp", help="Inference experiment name.")
    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        device=args.device,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        show=False,
        save_frames=True,
        use_simotm="RGBT",
        channels=4,
        save=True,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
