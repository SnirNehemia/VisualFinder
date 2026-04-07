import cv2
import os
from ultralytics import YOLO

def mine_hard_examples(video_path, model_path='runs/detect/train/weights/best.pt', target_conf=0.30):
    print(f"Loading model... mining all suspected items in {video_path}")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    # 1. Create the dedicated output directory
    output_dir = "output_suspects"
    os.makedirs(output_dir, exist_ok=True)

    frame_count = 0
    saved_count = 0

    print(f"Scanning... saving detections with >{target_conf*100}% confidence.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 2. Run inference with a lowered threshold to catch weak signals
        results = model.predict(source=frame, conf=target_conf, verbose=False)
        boxes = results[0].boxes

        # 3. If anything is detected, save it
        if len(boxes) > 0:
            annotated_frame = results[0].plot()
            filename = os.path.join(output_dir, f"suspect_frame_{frame_count:04d}.jpg")
            cv2.imwrite(filename, annotated_frame)
            saved_count += 1

        # Display (optional)
        cv2.imshow('Visual Finder - Hard Example Mining', results[0].plot())
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Mining interrupted by user.")
            break
            
        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Mining complete. Saved {saved_count} suspected frames to '{output_dir}'.")

if __name__ == '__main__':
    # TODO: Point this to the video where the model FAILED
    video_to_scan = r"data\scan_videos\seek_task_2.mp4" 
    mine_hard_examples(video_to_scan, model_path='runs/detect/YOLO26n_first/weights/best.pt')