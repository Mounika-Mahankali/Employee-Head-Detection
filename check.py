from ultralytics import YOLO
import cv2
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Load model
model = YOLO(
    r"C:\Users\MOUNIKA\Desktop\Training\head_count(ml)\head_dataset\best (3).pt"
)

# Hide tkinter window
Tk().withdraw()

# Select image
image_path = askopenfilename(
    title="Select Image",
    filetypes=[("Images", "*.jpg *.jpeg *.png")]
)

if image_path:

    results = model(
        image_path,
        conf=0.15,
        imgsz=1280
    )

    image = cv2.imread(image_path)

    boxes = results[0].boxes.xyxy.cpu().numpy()
    scores = results[0].boxes.conf.cpu().numpy()

    filtered_boxes = []

    # Simple duplicate removal
    for i in range(len(boxes)):

        x1, y1, x2, y2 = boxes[i]
        keep = True

        for fb in filtered_boxes:

            fx1, fy1, fx2, fy2 = fb

            xx1 = max(x1, fx1)
            yy1 = max(y1, fy1)
            xx2 = min(x2, fx2)
            yy2 = min(y2, fy2)

            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)

            area1 = (x2 - x1) * (y2 - y1)
            area2 = (fx2 - fx1) * (fy2 - fy1)

            union = area1 + area2 - inter

            iou = inter / union if union > 0 else 0

            if iou > 0.4:
                keep = False
                break

        if keep:
            filtered_boxes.append([x1, y1, x2, y2])

    # Draw points instead of boxes
    for box in filtered_boxes:

        x1, y1, x2, y2 = map(int, box)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        cv2.circle(
            image,
            (cx, cy),
            6,
            (0, 255, 0),
            -1
        )

    count = len(filtered_boxes)

    cv2.putText(
        image,
        f"Head Count: {count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    output_path = "result.jpg"

    cv2.imwrite(output_path, image)

    print(f"\nHeads Detected: {count}")
    print(f"Result saved: {os.path.abspath(output_path)}")

else:
    print("No image selected")