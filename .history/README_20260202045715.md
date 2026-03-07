# YOLO-CMFM

YOLO-CMFM is a multi-modal fusion project built on top of the Ultralytics YOLO codebase.
This repository provides training and inference scripts plus visualization helpers for
experiments with fused inputs.

## Features
- Multi-modal fusion training script
- Standard YOLO detection entrypoints
- Visualization utilities for heatmaps and labels

## Installation
Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start
### Train
```bash
python train_hybridfusion.py --data data/OGSOD.yaml
```

### Detect
```bash
python detect.py --weights path/to/model.pt --source path/to/images
```

## Data
Dataset configuration files live in `data/`. See `data/OGSOD.yaml` for an example.

## Project Structure
- `ultralytics/`: upstream Ultralytics code
- `train_hybridfusion.py`: multi-modal fusion training entrypoint
- `detect.py`, `val.py`: inference and evaluation
- `heatmap_vis.py`, `heatmap_sar.py`, `vis_yolo_labels.py`: visualization helpers
- `docs/`, `examples/`: documentation and examples

## Acknowledgements
This project is based on the Ultralytics YOLO open-source codebase.

## License
This repository is licensed under the GNU Affero General Public License v3.0.
See `LICENSE` for details.
