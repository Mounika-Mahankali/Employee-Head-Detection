import streamlit as st
from ultralytics import YOLO
import cv2
import os
import numpy as np

# Create folders
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load model
model = YOLO(r"C:\Users\MOUNIKA\Desktop\Training\head_count(ml)\head_dataset\best (3).pt")

st.title("Head Count Detection")

uploaded_file = st.file_uploader(
    "Upload Office Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    upload_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(upload_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    image = cv2.imread(upload_path)

    results = model(
        upload_path,
        conf=0.15,
        imgsz=1280
    )

    boxes = results[0].boxes.xyxy.cpu().numpy()

    filtered_boxes = []

    # Remove duplicate detections
    for box in boxes:

        x1, y1, x2, y2 = box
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
            filtered_boxes.append(box)

    # Draw points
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

    result_path = os.path.join(
        "results",
        f"result_{uploaded_file.name}"
    )

    cv2.imwrite(result_path, image)

    st.success(f"Detected Heads: {count}")

    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption="Detection Result",
        use_container_width=True
    )

    st.write(f"Saved Upload: {upload_path}")
    st.write(f"Saved Result: {result_path}")