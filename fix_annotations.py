import os
import glob

def fix_annotation_names(annotation_folder, frame_interval):
    # Find all text files that match the pattern
    txt_files = glob.glob(os.path.join(annotation_folder, 'frame_*.txt'))
    
    renamed_count = 0
    for txt_path in txt_files:
        dir_name, file_name = os.path.split(txt_path)
        try:
            txt_num = int(file_name.replace("frame_", "").replace(".txt", ""))
            # Reverses the frame_interval multiplication to match image sequence
            img_num = txt_num // frame_interval
            new_name = f"frame_{img_num:06d}.txt"
            new_path = os.path.join(dir_name, new_name)
            
            if txt_path != new_path:
                os.rename(txt_path, new_path)
                renamed_count += 1
        except ValueError:
            pass
            
if __name__ == "__main__":
    annotation_folder = r'data\reference_images\pacifier'
    frame_interval = 5
    fix_annotation_names(annotation_folder, frame_interval)