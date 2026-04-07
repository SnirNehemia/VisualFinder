import cv2
from ultralytics import YOLO

def process_room_scan(video_path, model_path='runs/detect/train/weights/best.pt', confidence=0.6):
    # 1. Load your fine-tuned model
    print(f"Loading custom model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}\nEnsure your best.pt file is in the correct directory.")
        return

    # 2. Open the room scan video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}")
        return

    print("Starting pipeline... Press 'q' to stop.")
    
    # 3. The Inference Loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video stream reached.")
            break

        # 4. Run inference on the current frame
        # conf=0.6 means we only care if the model is > 60% confident.
        # verbose=False stops the terminal from being flooded with print statements per frame.
        results = model.predict(source=frame, conf=confidence, verbose=False)

        # 5. Visualize the results on the frame
        # results[0].plot() automatically draws the bounding box and label
        annotated_frame = results[0].plot()

        # 6. Display the frame
        cv2.imshow('Visual Finder - Room Scan', annotated_frame)

        # Graceful exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Scan interrupted by user.")
            break

    # Cleanup memory
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # TODO: Replace with the path to a video of you panning around your room
    video_to_scan = r"data\scan_videos\seek_task_2.mp4" 
    model_path = r'runs/detect/YOLO26n_V0_V1_V2_V3/weights/best.pt'
    process_room_scan(video_to_scan, model_path=model_path, confidence=0.3)