import cv2
import os
from tqdm import tqdm

def extract_frames(video_path, output_folder, frame_interval=10):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    saved_count = 0
    for f in os.listdir(output_folder):
        if f.startswith("frame_") and f.endswith(".jpg"):
            try:
                num = int(f.replace("frame_", "").replace(".jpg", ""))
                if num >= saved_count:
                    saved_count = num + frame_interval
            except ValueError:
                pass

    container = cv2.VideoCapture(video_path)
    total_frames = int(container.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_count = 0
    extracted_count = 0
    
    with tqdm(total=total_frames) as pbar:
        while True:
            ret, frame = container.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                filename = f"frame_{saved_count:06d}.jpg"
                cv2.imwrite(os.path.join(output_folder, filename), frame)
                saved_count += frame_interval
                extracted_count += 1
            
            frame_count += 1
            pbar.update(1)
            
    container.release()
    print(f"Extracted {extracted_count} frames to {output_folder}")

def extract_frames_from_folder(folder_path, output_folder, frame_interval=10):
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv')
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        return
        
    video_files = [f for f in os.listdir(folder_path) if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"No video files found in '{folder_path}'.")
        return
        
    print(f"Found {len(video_files)} videos in '{folder_path}'. Starting batch extraction...")
    for video_file in video_files:
        video_path = os.path.join(folder_path, video_file)
        print(f"\nProcessing: {video_file}")
        extract_frames(video_path, output_folder, frame_interval)

# Usage
# extract_frames('reference_item.mp4', 'data/reference_images')

if __name__ == "__main__":
    
    source_path = r"data\reference_videos\bottle\V3" # Can be a video file or a folder
    # source_path = r"data\reference_videos\bottle\V1\dark3.mp4"
    output_folder = r'data\reference_images\bottle\V3'
    frame_interval = 4  # Adjust this value to extract frames at different intervals
    
    if os.path.isdir(source_path):
        extract_frames_from_folder(source_path, output_folder, frame_interval)
    elif os.path.isfile(source_path):
        extract_frames(source_path, output_folder, frame_interval)
    else:
        print(f"Path does not exist: {source_path}")