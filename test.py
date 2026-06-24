import os
import random
import shutil

dataset_dir = r"C:\Users\MOUNIKA\Desktop\Training\head_count(ml)\head_dataset"

images_dir = os.path.join(dataset_dir, "images")
labels_dir = os.path.join(dataset_dir, "labels")

for split in ["train", "val"]:
    os.makedirs(os.path.join(dataset_dir, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, split, "labels"), exist_ok=True)

images = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]

random.shuffle(images)

split_index = int(len(images) * 0.8)

train_images = images[:split_index]
val_images = images[split_index:]

for img in train_images:
    shutil.copy(os.path.join(images_dir, img),
                os.path.join(dataset_dir, "train", "images", img))

    txt = img.replace(".jpg", ".txt")
    shutil.copy(os.path.join(labels_dir, txt),
                os.path.join(dataset_dir, "train", "labels", txt))

for img in val_images:
    shutil.copy(os.path.join(images_dir, img),
                os.path.join(dataset_dir, "val", "images", img))

    txt = img.replace(".jpg", ".txt")
    shutil.copy(os.path.join(labels_dir, txt),
                os.path.join(dataset_dir, "val", "labels", txt))

print("Done")