import cv2
from ultralytics import YOLO
from IPython.display import display, clear_output
from PIL import Image
import time

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

# Open a connection to the webcam
cap = cv2.VideoCapture(0)

try:
    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam.")
            break

        # Run YOLOv8 inference on the frame
        results = model(frame)[0]

       
        annotated = results.plot()

      
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

       
        img = Image.fromarray(rgb)
        clear_output(wait=True)
        display(img)

        
        time.sleep(0.05)

except KeyboardInterrupt:
    print("Stopped by user.")

finally:
    
    cap.release()