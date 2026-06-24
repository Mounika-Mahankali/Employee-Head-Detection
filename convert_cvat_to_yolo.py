import os
import xml.etree.ElementTree as ET

DATASET_DIR = r"C:\Users\MOUNIKA\Desktop\Training\head_count(ml)\head_dataset"

XML_FILE = os.path.join(DATASET_DIR, "annotations.xml")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")

os.makedirs(LABELS_DIR, exist_ok=True)

tree = ET.parse(XML_FILE)
root = tree.getroot()

for image in root.findall("image"):

    image_name = image.attrib["name"]
    width = float(image.attrib["width"])
    height = float(image.attrib["height"])

    label_file = os.path.join(
        LABELS_DIR,
        os.path.splitext(image_name)[0] + ".txt"
    )

    lines = []

    for box in image.findall("box"):

        xtl = float(box.attrib["xtl"])
        ytl = float(box.attrib["ytl"])
        xbr = float(box.attrib["xbr"])
        ybr = float(box.attrib["ybr"])

        x_center = ((xtl + xbr) / 2) / width
        y_center = ((ytl + ybr) / 2) / height

        box_width = (xbr - xtl) / width
        box_height = (ybr - ytl) / height

        lines.append(
            f"0 {x_center} {y_center} {box_width} {box_height}"
        )

    with open(label_file, "w") as f:
        f.write("\n".join(lines))

print("Conversion Completed!")