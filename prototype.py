from ultralytics import YOLO
import cv2

# 1. Load a pre-trained YOLOv8n model
# model = YOLO('yolov8n.pt') 
model = YOLO('yolo26s.pt') 

# 2. Path to one of your extracted frames
img_path = 'data/reference_images/WhatsApp Image 2026-04-01 at 00.05.43.jpeg' 

# 3. Run inference
results = model(img_path)

# 4. Visualize the results
for r in results:
    im_array = r.plot()  # Plot the bounding boxes on the image
    cv2.namedWindow('YOLO Prototype Detection', cv2.WINDOW_NORMAL)
    cv2.imshow('YOLO Prototype Detection', im_array)
    cv2.waitKey(0)  # Press any key to close the window

cv2.destroyAllWindows()