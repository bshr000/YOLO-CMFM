import warnings
warnings.filterwarnings('ignore')

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(R'/mnt/data/zxy/YOLOv11-RGBT-vedai/train_program_ogsod/runs/train/yolo11s-hybridfusion-CMFM(Add)-400/weights/best.pt')
    model.val(data=r'/mnt/data/zxy/YOLOv11-RGBT-vedai/data/OGSOD.yaml',
              split='val',
              project='runs/val',
              name='yolo11s-hybridfusion-Add-400',
              imgsz=640,
              batch=16,
              use_simotm="RGBT",
              channels=4,
              # rect=False,
              save_json=True, # if you need to cal coco metrice
              )