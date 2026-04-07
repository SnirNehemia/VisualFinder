import os
import shutil
from pathlib import Path

def create_yolo_split(image_source_dir, label_source_dir, output_dir, split_ratio=0.8):
    """
    Sequentially splits video frames from separate image and label folders
    to prevent data leakage.
    """
    # 1. Setup the strict YOLO directory structure
    for split in ['train', 'val']:
        for data_type in ['images', 'labels']:
            os.makedirs(Path(output_dir) / data_type / split, exist_ok=True)

    # 2. Get all images and sort them alphabetically/numerically to maintain video order
    images = sorted([f for f in os.listdir(image_source_dir) if f.endswith(('.jpg', '.png'))])
    
    if not images:
        print(f"No images found in the source directory: {image_source_dir}")
        return

    # 3. Calculate the split index
    split_index = int(len(images) * split_ratio)
    train_imgs = images[-split_index:]
    val_imgs = images[:-split_index]

    # 4. Utility function to copy files
    def copy_files(img_list, split_name):
        for img in img_list:
            # Copy Image
            shutil.copy(Path(image_source_dir) / img, Path(output_dir) / 'images' / split_name / img)
            
            # Copy corresponding YOLO Label
            label_name = img.rsplit('.', 1)[0] + '.txt'
            label_path = Path(label_source_dir) / label_name
            
            if label_path.exists():
                shutil.copy(label_path, Path(output_dir) / 'labels' / split_name / label_name)
            else:
                # If no label exists, create an empty one (useful for background-only frames)
                open(Path(output_dir) / 'labels' / split_name / label_name, 'w').close()

    print(f"Executing Sequential Split: {len(train_imgs)} Train | {len(val_imgs)} Val")
    copy_files(train_imgs, 'train')
    copy_files(val_imgs, 'val')
    print(f"Data successfully formatted in '{output_dir}'")

# --- EXECUTION ---
# Update paths to point to your gathered image and label folders
image_dir = r'data\reference_images\bottle\ALL_V0-V3'
label_dir = r'data\reference_labels\bottle\ALL_V0-V3'
output_dir = r'data\bottle_dataset_V0-V3_YOLO'

create_yolo_split(image_source_dir=image_dir,
                  label_source_dir=label_dir,
                  output_dir=output_dir)