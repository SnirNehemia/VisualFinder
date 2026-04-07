import cv2
import os
from ultralytics import YOLO

def generate_pseudo_labels(video_path, model_path='runs/detect/train/weights/best.pt', output_folder='v2_dataset', conf_thresh=0.40, frame_interval=10):
    print(f"Booting Auto-Label Pipeline using V1 Model: {model_path}")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    # 1. Setup strict directory structure
    images_dir = os.path.join(output_folder, 'images')
    labels_dir = os.path.join(output_folder, 'labels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_count = 0
    saved_count = 0

    print("Extracting frames and generating pseudo-labels...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process every Nth frame to ensure data variance
        if frame_count % frame_interval == 0:
            # Run Inference - notice we lowered the confidence slightly 
            # to catch edge cases for human review
            results = model.predict(source=frame, conf=conf_thresh, verbose=False)
            
            # Define paired filenames
            base_name = f"{video_name}_auto_scan_{saved_count:05d}"
            img_path = os.path.join(images_dir, f"{base_name}.jpg")
            txt_path = os.path.join(labels_dir, f"{base_name}.txt")

            # Save the raw image (NO bounding boxes drawn on it!)
            cv2.imwrite(img_path, frame)

            # Extract Normalized Coordinates and Save to .txt
            boxes = results[0].boxes
            
            with open(txt_path, 'w') as f:
                if len(boxes) > 0:
                    # xywhn gives normalized [x_center, y_center, width, height]
                    # We move the tensor to the CPU and convert to a numpy array
                    coords = boxes.xywhn.cpu().numpy()
                    classes = boxes.cls.cpu().numpy()
                    
                    for cls_id, coord in zip(classes, coords):
                        # YOLO format: class x_center y_center width height
                        line = f"{int(cls_id)} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f} {coord[3]:.6f}\n"
                        f.write(line)
                
                # Note: If no boxes are found, it saves an empty .txt file. 
                # This is intentional! It teaches the model what "background" looks like.
                        
            saved_count += 1
            
        frame_count += 1

    cap.release()
    print(f"Auto-labeling complete. Generated {saved_count} image/label pairs in '{output_folder}'.")

def generate_pseudo_labels_from_folder(folder_path, model_path='runs/detect/train/weights/best.pt', output_folder='v2_dataset', conf_thresh=0.40, frame_interval=10):
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv')
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
        return
        
    video_files = [f for f in os.listdir(folder_path) if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"No video files found in '{folder_path}'.")
        return
        
    print(f"Found {len(video_files)} videos in '{folder_path}'. Starting batch auto-labeling...")
    for video_file in video_files:
        video_path = os.path.join(folder_path, video_file)
        print(f"\nProcessing: {video_file}")
        generate_pseudo_labels(video_path, model_path, output_folder, conf_thresh, frame_interval)

if __name__ == '__main__':
    source_path = r'data\reference_videos\bottle\V2' # Can be a video file or a folder
    model_path = r'runs/detect/YOLO26s_V0_V1/weights/best.pt'
    output_folder = 'bottle_dataset_V0_V1_V2'
    frame_interval = 4
    
    if os.path.isdir(source_path):
        generate_pseudo_labels_from_folder(source_path, model_path, output_folder, frame_interval=frame_interval)
    elif os.path.isfile(source_path):
        generate_pseudo_labels(source_path, model_path, output_folder, frame_interval=frame_interval)
    else:
        print(f"Path does not exist: {source_path}")