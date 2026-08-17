"""Lightweight CPU smoke test for the vendored YOLO-CMFM package."""

import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "yolo-cmfm-ci"))
os.environ.setdefault("YOLO_VERBOSE", "False")

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.Addmodules import CMFM_lega_cross_gate2  # noqa: E402


def main():
    package_path = Path(ultralytics.__file__).resolve()
    assert package_path.is_relative_to(ROOT), f"Imported external ultralytics package: {package_path}"

    model_config = ROOT / "multimodels" / "11s-hybridfusion-CMFM_lega_cross_gate2.yaml"
    assert model_config.is_file(), f"Model config not found: {model_config}"

    model = YOLO(str(model_config))
    assert model.model is not None, "YOLO-CMFM model construction returned no model"
    assert any(
        isinstance(module, CMFM_lega_cross_gate2) for module in model.model.modules()
    ), "CMFM_lega_cross_gate2 was not constructed from the model YAML"

    print("YOLO-CMFM import successful")
    print(f"Local package: {package_path}")
    print(f"Model config: {model_config}")
    print("CMFM model construction successful")


if __name__ == "__main__":
    main()
