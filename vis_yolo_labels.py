import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent

# 类别名字，可以在这里填上；否则用 class_0, class_1 ...
CLASS_NAMES = None
# 例如：
# CLASS_NAMES = ["car", "truck", "plane", "ship", "tank", "harbor", ...]


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize YOLO labels on dataset images.")
    parser.add_argument("--images", default=str(ROOT / "datasets/OGSOD/images/infrared"), help="Input image directory.")
    parser.add_argument("--labels", default=str(ROOT / "datasets/OGSOD/labels/infrared"), help="YOLO label directory.")
    parser.add_argument("--output", default=str(ROOT / "runs/label-visualization"), help="Output directory.")
    return parser.parse_args()


def get_class_names(max_cls_id):
    """
    如果没有指定 CLASS_NAMES，则根据最大类别ID自动生成占位名
    """
    global CLASS_NAMES
    if CLASS_NAMES is None:
        CLASS_NAMES = [f"class_{i}" for i in range(max_cls_id + 1)]
    return CLASS_NAMES


# def generate_colors(num_classes):
#     """
#     为每个类别生成一个固定颜色
#     """
#     colors = np.random.uniform(0, 255, size=(num_classes, 3)).astype(int)
#     return colors

def generate_colors(num_classes):
    # 固定颜色表（按 class_id 排列）
    fixed_colors = np.array([
        # [139, 182, 153],   # class 0
        # [138, 108, 164],   # class 1
        # [111, 227, 245],   # class 2
        [153, 182, 139],   # class 0
        [164, 108, 138],   # class 1
        [245, 227, 111],   # class 2
    ])

    if num_classes > len(fixed_colors):
        raise ValueError(f"类数量为 {num_classes}，但只提供了 {len(fixed_colors)} 个固定颜色，请补充颜色！")

    return fixed_colors[:num_classes]

def draw_box(img, box, color, label_text=None):
    """
    从你给的 yolov11_heatmap 中提取出来的画框逻辑简化版：
    - box: [x1, y1, x2, y2]
    - color: (B, G, R)
    """
    x1, y1, x2, y2 = list(map(int, box))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label_text is not None:
        cv2.putText(
            img,
            label_text,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            lineType=cv2.LINE_AA,
        )
    return img


def load_yolo_labels(label_path):
    """
    加载 YOLO 格式标注:
    每行: class_id cx cy w h (归一化)
    返回: [(cls_id, x1, y1, x2, y2), ...]，坐标为绝对像素
    """
    if not os.path.exists(label_path):
        return []

    boxes = []
    with open(label_path, "r") as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            cx = float(parts[1])
            cy = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            boxes.append((cls_id, cx, cy, w, h))
    return boxes


def yolo_to_xyxy(boxes, img_w, img_h):
    """
    将 YOLO 标注(归一化 cx,cy,w,h) 转为像素级 x1,y1,x2,y2
    输入: [(cls_id, cx, cy, w, h), ...]
    输出: [(cls_id, x1, y1, x2, y2), ...]
    """
    result = []
    for cls_id, cx, cy, w, h in boxes:
        cx_abs = cx * img_w
        cy_abs = cy * img_h
        w_abs = w * img_w
        h_abs = h * img_h

        x1 = cx_abs - w_abs / 2
        y1 = cy_abs - h_abs / 2
        x2 = cx_abs + w_abs / 2
        y2 = cy_abs + h_abs / 2

        result.append((cls_id, x1, y1, x2, y2))
    return result


def main():
    args = parse_args()

    global cv2, np
    import cv2
    import numpy as np

    np.random.seed(0)
    img_dir = args.images
    label_dir = args.labels
    save_dir = args.output

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"图像目录不存在: {img_dir}")
    if not os.path.isdir(label_dir):
        raise FileNotFoundError(f"标签目录不存在: {label_dir}")
    os.makedirs(save_dir, exist_ok=True)

    # 先扫一遍，找到最大的类别ID，用来生成 class_names / 颜色
    max_cls_id = -1
    for name in os.listdir(label_dir):
        if not name.endswith(".txt"):
            continue
        label_path = os.path.join(label_dir, name)
        boxes = load_yolo_labels(label_path)
        for cls_id, *_ in boxes:
            if cls_id > max_cls_id:
                max_cls_id = cls_id

    if max_cls_id < 0:
        print("标签目录下没有有效的标注文件。")
        return

    class_names = get_class_names(max_cls_id)
    colors = generate_colors(len(class_names))

    # 打印类别和颜色（和你之前做的一样，方便核对）
    print("\n==== Class Colors (Bounding Box Colors) ====")
    for i, cname in enumerate(class_names):
        print(f"{cname}: {colors[i].tolist()}")
    print("===========================================\n")

    # 遍历图像，可视化对应标签
    img_files = [f for f in os.listdir(img_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))]

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(label_dir, label_name)

        img = cv2.imread(img_path)
        if img is None:
            print(f"[Warning] 图像读取失败: {img_path}")
            continue

        h, w = img.shape[:2]
        yolo_boxes = load_yolo_labels(label_path)
        if len(yolo_boxes) == 0:
            print(f"[Info] 无标注: {label_path}")
            # 也可以选择直接跳过不保存
            # continue

        xyxy_boxes = yolo_to_xyxy(yolo_boxes, w, h)

        # 画框
        for cls_id, x1, y1, x2, y2 in xyxy_boxes:
            color = tuple(int(c) for c in colors[cls_id])
            cls_name = class_names[cls_id]
            # label_text = f"{cls_name}"
            img = draw_box(img, [x1, y1, x2, y2], color
                        #    , label_text
                           )

        save_path = os.path.join(save_dir, img_name)
        cv2.imwrite(save_path, img)
        print(f"Saved: {save_path}")

    print("全部可视化完成！输出目录：", save_dir)


if __name__ == "__main__":
    main()
