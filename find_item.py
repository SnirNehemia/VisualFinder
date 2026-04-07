import cv2
from ultralytics import YOLO

def locate_and_extract(video_path, model_path='runs/detect/train/weights/best.pt', target_conf=0.75, required_frames=5):
    print(f"Loading model... scanning for item (Requires {required_frames} consecutive frames).")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    consecutive_detections = 0
    best_conf = 0.0
    best_frame = None
    target_timestamp = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Finished scanning video.")
            break

        # Run inference with a higher confidence threshold
        results = model.predict(source=frame, conf=target_conf, verbose=False)
        boxes = results[0].boxes

        if len(boxes) > 0:
            # The model sees *something* in this frame
            consecutive_detections += 1
            
            # Track the highest confidence detection we see
            current_conf = float(boxes[0].conf[0])
            if current_conf > best_conf:
                best_conf = current_conf
                best_frame = results[0].plot() # Save the image with the bounding box drawn
                
                # Calculate exact timestamp in seconds
                target_timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            # If we see it for enough frames in a row, we lock it in!
            if consecutive_detections >= required_frames:
                print("\n✅ TARGET ACQUIRED!")
                print(f"Timestamp: {target_timestamp:.2f} seconds")
                print(f"Peak Confidence: {best_conf:.2%}")
                
                # Save the evidence to disk
                cv2.imwrite("item_found.jpg", best_frame)
                print("Evidence saved as 'item_found.jpg'.")
                break # Stop the search
                
        else:
            # If the model loses sight of the item, reset the counter
            # This completely eliminates 1-frame false positive "flickers"
            consecutive_detections = 0

        # Optional: Show the scan in real-time
        cv2.imshow('Visual Finder', results[0].plot())
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    video_to_scan = r"data\scan_videos\seek_task_1.mp4" 
    locate_and_extract(video_to_scan, model_path='runs/detect/YOLO26n_V0_V1_V2_V3/weights/best.pt', target_conf=0.3)