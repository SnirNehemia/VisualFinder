import os
import shutil
from pathlib import Path

def gather_data(image_dirs, label_dirs, dest_image_dir, dest_label_dir):
    # Create destination directories if they don't exist
    os.makedirs(dest_image_dir, exist_ok=True)
    os.makedirs(dest_label_dir, exist_ok=True)

    # Ensure the number of image and label directories match
    if len(image_dirs) != len(label_dirs):
        print("Error: The number of image directories and label directories must match.")
        return

    copied_count = 0

    for img_dir, lbl_dir in zip(image_dirs, label_dirs):
        img_path_obj = Path(img_dir)
        lbl_path_obj = Path(lbl_dir)
        
        # Extract the prefix from the folder name (e.g., 'V1' or 'V0')
        prefix = img_path_obj.name
        
        if not img_path_obj.exists():
            print(f"Warning: Image directory {img_dir} does not exist. Skipping.")
            continue

        # Get all .jpg files in the current image directory
        images = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]

        for img_name in images:
            source_img_path = img_path_obj / img_name
            
            # The corresponding label should have the same base name but .txt extension
            base_name = os.path.splitext(img_name)[0]
            lbl_name = base_name + '.txt'
            source_lbl_path = lbl_path_obj / lbl_name

            # New filenames with prefix to avoid collisions
            dest_img_name = f"{prefix}_{img_name}"
            dest_lbl_name = f"{prefix}_{lbl_name}"

            dest_img_path = Path(dest_image_dir) / dest_img_name
            dest_lbl_path = Path(dest_label_dir) / dest_lbl_name

            # Copy image
            shutil.copy(source_img_path, dest_img_path)

            # Check if label exists and copy, otherwise create an empty one
            if source_lbl_path.exists():
                shutil.copy(source_lbl_path, dest_lbl_path)
            else:
                # Create empty label if it doesn't exist to ensure every image has a label
                open(dest_lbl_path, 'w').close()
            
            copied_count += 1

    print(f"Successfully gathered {copied_count} image-label pairs into '{dest_image_dir}' and '{dest_label_dir}'.")

if __name__ == '__main__':
    # Source directories
    source_image_folders = [
        r'data\reference_images\bottle\V0',
        r'data\reference_images\bottle\V1',
        r'data\reference_images\bottle\V2_postCVAT',
        r'data\reference_images\bottle\V3',
    ]
    
    source_label_folders = [
        r'data\reference_labels\bottle\V0',
        r'data\reference_labels\bottle\V1',
        r'data\reference_labels\bottle\V2_postCVAT',
        r'data\reference_labels\bottle\V3',
    ]
    
    # Destination directories
    # Note: Separated destination folders for images and labels to maintain YOLO requirements
    destination_image_folder = r'data\reference_images\bottle\ALL_V0-V3'
    destination_label_folder = r'data\reference_labels\bottle\ALL_V0-V3'
    
    gather_data(source_image_folders, source_label_folders, destination_image_folder, destination_label_folder)