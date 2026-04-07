import os
from pathlib import Path

def create_yolo_txt(folder_path, output_txt_path='train.txt', local_path='data/obj_train_data/'):
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"Error: The folder '{folder_path}' does not exist.")
        return

    # Standard image extensions used in YOLO
    valid_extensions = {'.jpg', '.jpeg', '.png'}
    
    count = 0
    # Open the text file in write mode
    with open(output_txt_path, 'w') as f:
        # rglob finds files recursively, useful if you have subfolders like images/train/
        for file_path in folder.rglob('*'):
            if file_path.suffix.lower() in valid_extensions:
                # Use local relative paths formatted with forward slashes
                rel_path = file_path.relative_to(folder).as_posix()
                formatted_path = f"{local_path.rstrip('/')}/{rel_path}"
                f.write(f"{formatted_path}\n")
                count += 1
                
    print(f"Successfully wrote {count} image paths to '{output_txt_path}'.")

if __name__ == '__main__':
    # TODO: Update this to point to the folder containing your training images
    source_folder = r'data\bottle_dataset_V0_V1_V2_YOLO\obj_train_data'
    output_txt = r'data\bottle_dataset_V0_V1_V2_YOLO\train.txt'
    local_path = 'data/obj_train_data/'
    
    create_yolo_txt(source_folder, output_txt, local_path)