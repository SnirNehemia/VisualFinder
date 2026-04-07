import cv2
from ultralytics import YOLO
import os
import time
from tqdm import tqdm

def demonstrate_room_scan(video_path, model_path, output_video_path, confidence=0.6, required_consecutive_frames=5, pause_duration=2):
    """
    Scans a video for a target item, creating a new video that highlights
    detections and pauses when the item is identified for a sustained period.

    Args:
        video_path (str): Path to the input video file.
        model_path (str): Path to the trained YOLO model weights (.pt file).
        output_video_path (str): Path to save the demonstration video.
        confidence (float): Minimum confidence threshold for a detection to be considered.
        required_consecutive_frames (int): Number of consecutive frames the item must be
                                           detected to trigger the "item found" pause.
        pause_duration (int): Duration in seconds to pause the video when an item is found.
    """
    print(f"Loading custom model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}\nEnsure your best.pt file is in the correct directory.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define the codec and create VideoWriter object
    # 'mp4v' is a good cross-platform codec for .mp4 files
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"Error: Could not create video writer for {output_video_path}")
        cap.release()
        return

    print(f"Starting demonstration scan. Output will be saved to '{output_video_path}'.")
    print(f"Looking for item with >{confidence*100:.0f}% confidence over {required_consecutive_frames} consecutive frames.")

    consecutive_detections = 0
    item_found_triggered = False
    frames_to_pause_count = 0
    
    # Calculate how many frames to write for the pause effect
    frames_for_pause = int(fps * pause_duration)

    with tqdm(total=total_frames, desc="Processing Video") as pbar:
        while cap.isOpened():
            # If we are in a pause state, write the last 'found' frame
            # and loop again. This avoids reading a new frame from the source.
            if item_found_triggered and frames_to_pause_count > 0:
                out.write(last_found_frame)
                frames_to_pause_count -= 1
                continue

            # If not in a pause, read the next frame and process it.
            ret, frame = cap.read()
            if not ret:
                break
            
            pbar.update(1) # A frame was consumed from the source.

            # Run inference on the new frame
            results = model.predict(source=frame, conf=confidence, verbose=False)
            annotated_frame = results[0].plot() # Get frame with detections drawn

            boxes = results[0].boxes
            
            if len(boxes) > 0:
                consecutive_detections += 1
                # Check if the pause condition is met FOR THE FIRST TIME
                if consecutive_detections >= required_consecutive_frames and not item_found_triggered:
                    item_found_triggered = True
                    frames_to_pause_count = frames_for_pause
                    
                    # Create the special "found" frame that will be used for the pause
                    last_found_frame = annotated_frame.copy()

                    text = "ITEM FOUND!"
                    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
                    text_x = (width - text_width) // 2
                    text_y = height - 50
                    cv2.rectangle(last_found_frame, (text_x - 10, text_y - text_height - 10), 
                                  (text_x + text_width + 10, text_y + baseline + 10), 
                                  (0, 0, 255), -1)
                    cv2.putText(last_found_frame, text, (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
                    
                    print(f"\n--- Item identified at frame {pbar.n}! Pausing for {pause_duration} seconds. ---")
                    
                    # Write the first frame of the pause and start the pause loop
                    out.write(last_found_frame)
                    frames_to_pause_count -= 1
                    continue
            else:
                # If we lose the item, reset the counters and the trigger
                consecutive_detections = 0
                item_found_triggered = False

            # Write the current frame to the output video
            out.write(annotated_frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nDemonstration video saved to '{output_video_path}'.")

if __name__ == '__main__':
    # --- Configuration for Demonstration ---
    video_to_process = r"data\scan_videos\seek_task_5.mp4" 
    model_weights = r'runs/detect/YOLO26n_V0_V1_V2_V3/weights/best.pt' # Path to your trained model
    output_demo_video = r'data\demonstration_videos\item_found_demo_5.mp4'
    
    # Adjust these parameters for your desired demonstration effect
    detection_confidence = 0.5      # Lower confidence to show more detections, higher for stricter
    consecutive_frames_for_trigger = 3 # How many frames it must be seen to trigger the "found" state
    pause_duration_seconds = 1.5      # How long the video pauses when item is found

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_demo_video), exist_ok=True)

    demonstrate_room_scan(
        video_path=video_to_process,
        model_path=model_weights,
        output_video_path=output_demo_video,
        confidence=detection_confidence,
        required_consecutive_frames=consecutive_frames_for_trigger,
        pause_duration=pause_duration_seconds
    )