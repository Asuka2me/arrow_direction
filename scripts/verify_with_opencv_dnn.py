"""
等价验证脚本：
使用与 C++ (src/arrow_direction.cpp) 完全一致的：
  1. 图像预处理（减弱反光 + 减弱磨损 CLAHE + 减弱模糊 USM）
  2. Letterbox + OpenCV DNN (arrow_model.onnx) 推理 + NMS
  3. 方向角计算与 8 方向判定
并与原版 PyTorch Ultralytics (arrow_model.pt) 在 24 张测试图上逐张比对，验证一致性。
"""
import math
import os
import cv2
import numpy as np
from ultralytics import YOLO

PT_MODEL = r"F:\software\JetBrains\program\fdj--main\backend\models\arrow_model.pt"
ONNX_MODEL = r"F:\software\JetBrains\program\arrow_direction\models\arrow_model.onnx"
TEST_DIR = r"F:\software\JetBrains\program\fdj--main\箭头方向\箭头方向"

DIR_NAMES = {
    0: "向右(0)", 1: "右上(1)", 2: "向上(2)", 3: "左上(3)",
    4: "向左(4)", 5: "左下(5)", 6: "向下(6)", 7: "右下(7)",
    -1: "未知(-1)",
}


def calculate_angle(tail, head):
    return math.degrees(math.atan2(-(head[1] - tail[1]), head[0] - tail[0]))


def determine_direction_id(angle):
    if -22.5 < angle <= 22.5:
        return 0
    elif 22.5 < angle <= 67.5:
        return 1
    elif 67.5 < angle <= 112.5:
        return 2
    elif 112.5 < angle <= 157.5:
        return 3
    elif angle > 157.5 or angle <= -157.5:
        return 4
    elif -157.5 < angle <= -112.5:
        return 5
    elif -112.5 < angle <= -67.5:
        return 6
    elif -67.5 < angle <= -22.5:
        return 7
    return -1


def preprocess_cpp_equivalent(bgr_img):
    img = bgr_img.copy()

    # 1. 减弱反光
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    high_v = (v > 235).astype(np.uint8) * 255
    low_s = (s <= 40).astype(np.uint8) * 255
    glare_mask = cv2.bitwise_and(high_v, low_s)
    glare_pixels = cv2.countNonZero(glare_mask)
    total_pixels = img.shape[0] * img.shape[1]
    if glare_pixels > max(10, total_pixels // 10000) and glare_pixels < total_pixels // 4:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        glare_mask = cv2.dilate(glare_mask, kernel)
        inpainted = cv2.inpaint(img, glare_mask, 3.0, cv2.INPAINT_TELEA)
        img = cv2.addWeighted(inpainted, 0.55, img, 0.45, 0.0)

    # 2. 减弱磨损 (Lab CLAHE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    img = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_Lab2BGR)

    # 3. 减弱模糊 (USM)
    blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
    img = cv2.addWeighted(img, 1.35, blurred, -0.35, 0.0)
    return img


def letterbox(src, target=640):
    h, w = src.shape[:2]
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = target - nw, target - nh
    top, left = dh // 2, dw // 2
    padded = cv2.copyMakeBorder(
        resized, top, dh - top, left, dw - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return padded, scale, left, top


def infer_opencv_dnn(net, bgr_img, use_preprocess=True):
    inp = preprocess_cpp_equivalent(bgr_img) if use_preprocess else bgr_img
    padded, scale, pad_x, pad_y = letterbox(inp, 640)
    blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    out = net.forward()  # [1, 11, 8400]
    preds = out[0].T     # [8400, 11]

    mask = preds[:, 4] >= 0.10
    cands = preds[mask]
    if len(cands) == 0:
        return -1, 0.0

    boxes = []
    scores = []
    for row in cands:
        cx, cy, w, h, conf = row[:5]
        boxes.append([int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(w)), int(round(h))])
        scores.append(float(conf))

    idxs = cv2.dnn.NMSBoxes(boxes, scores, 0.10, 0.50)
    if len(idxs) == 0:
        return -1, 0.0

    idxs = sorted(np.array(idxs).reshape(-1).tolist(), key=lambda i: scores[i], reverse=True)
    for i in idxs:
        row = cands[i]
        tail_conf, head_conf = row[7], row[10]
        if tail_conf < 0.10 or head_conf < 0.10:
            continue
        tail = ((row[5] - pad_x) / scale, (row[6] - pad_y) / scale)
        head = ((row[8] - pad_x) / scale, (row[9] - pad_y) / scale)
        ang = calculate_angle(tail, head)
        d = determine_direction_id(ang)
        if d != -1:
            return d, scores[i]
    return -1, 0.0


def infer_pytorch(yolo_model, bgr_img):
    results = yolo_model(source=bgr_img, conf=0.1, iou=0.5, agnostic_nms=True, verbose=False)
    for r in results:
        if r.keypoints is None or r.keypoints.data is None:
            continue
        for kp in r.keypoints.data.cpu().numpy():
            if len(kp) < 2:
                continue
            if kp[0][2] < 0.1 or kp[1][2] < 0.1:
                continue
            ang = calculate_angle(kp[0][:2], kp[1][:2])
            d = determine_direction_id(ang)
            if d != -1:
                return d
    return -1


def main():
    yolo_model = YOLO(PT_MODEL)
    net = cv2.dnn.readNetFromONNX(ONNX_MODEL)

    files = sorted(
        [f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))],
        key=lambda x: (int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else 9999, x),
    )

    match_raw = 0
    match_pre = 0
    print(f"{'文件':<10} | {'PyTorch原版':<10} | {'ONNX原图':<10} | {'ONNX+预处理':<12} | {'置信度':<6}")
    print("-" * 62)
    for fname in files:
        fpath = os.path.join(TEST_DIR, fname)
        data = np.fromfile(fpath, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        d_pt = infer_pytorch(yolo_model, img)
        d_raw, _ = infer_opencv_dnn(net, img, use_preprocess=False)
        d_pre, conf_pre = infer_opencv_dnn(net, img, use_preprocess=True)

        if d_pt == d_raw:
            match_raw += 1
        if d_pt == d_pre:
            match_pre += 1

        flag = "" if (d_pt == d_raw == d_pre) else "  <-- 差异"
        print(f"{fname:<10} | {DIR_NAMES[d_pt]:<10} | {DIR_NAMES[d_raw]:<10} | {DIR_NAMES[d_pre]:<12} | {conf_pre:.3f}{flag}")

    print("-" * 62)
    print(f"共 {len(files)} 张图 | ONNX原图与PyTorch一致: {match_raw}/{len(files)} | ONNX+预处理与PyTorch一致: {match_pre}/{len(files)}")


if __name__ == "__main__":
    main()
