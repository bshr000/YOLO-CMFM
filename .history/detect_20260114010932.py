import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(R"E:\zpersonal\Github\YOLO-CMFM\YOLO-CMFM\runs\train\yolo11s-hybridfusion-CMFM-400-OGSOD-True\weights\best.pt") # select your model.pt path
    model.predict(source=r"E:\zpersonal\Github\YOLO-CMFM\YOLO-CMFM\data\OGSOD.yaml",
                  imgsz=640,
                  project='runs/detect',
                  name='exp',
                  show=False,
                  save_frames=True,
                  use_simotm="RGBT",
                  channels=4,
                  save=True,
                  # conf=0.2,
                  # visualize=True # visualize model features maps
                )