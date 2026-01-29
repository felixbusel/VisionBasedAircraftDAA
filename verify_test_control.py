import os
import cv2
import pandas as pd

DATASET_DIR = os.path.join("datasets", "test_control")
IMG_DIR = os.path.join(DATASET_DIR, "images", "train")
LBL_DIR = os.path.join(DATASET_DIR, "labels", "train")
STATE_CSV = os.path.join(DATASET_DIR, "state_data.csv")

def yolo_to_pixels(line, W, H):
    c, xc, yc, w, h = line.strip().split()
    xc, yc, w, h = map(float, (xc, yc, w, h))
    x1 = int((xc - w/2) * W)
    y1 = int((yc - h/2) * H)
    x2 = int((xc + w/2) * W)
    y2 = int((yc + h/2) * H)
    return max(0,x1), max(0,y1), min(W-1,x2), min(H-1,y2)

df = pd.read_csv(STATE_CSV)
df["image_id"] = df["image_id"].astype(int)

for img_name in sorted(os.listdir(IMG_DIR)):
    if not img_name.lower().endswith((".jpg", ".png")):
        continue

    img_id = int(os.path.splitext(img_name)[0])
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, f"{img_id}.txt")

    img = cv2.imread(img_path)
    H, W = img.shape[:2]

    # draw YOLO bbox (green)
    if os.path.exists(lbl_path):
        with open(lbl_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                x1, y1, x2, y2 = yolo_to_pixels(line, W, H)
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

    # draw intruder center point from state_data.csv (blue dot)
    row = df[df["image_id"] == img_id]
    if len(row) == 1:
        intr_x = int(float(row.iloc[0]["intr_x"]))
        intr_y = int(float(row.iloc[0]["intr_y"]))
        cv2.circle(img, (intr_x, intr_y), 6, (255,0,0), -1)

    cv2.imshow("green=YOLO box, blue=center", img)
    key = cv2.waitKey(0)
    if key == 27:  # ESC quits
        break

cv2.destroyAllWindows()
