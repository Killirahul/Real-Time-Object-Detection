from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import requests

# Download the image
img_url = 'https://ultralytics.com/images/zidane.jpg'
img_path = 'zidane.jpg'
response = requests.get(img_url)
with open(img_path, 'wb') as f:
    f.write(response.content)

# Load the pretrained YOLOv8 model
model = YOLO('yolov8n.pt')  # Use yolov8n.pt or yolov8s.pt

# Run detection on the local image
results = model(img_path)

# Print results
print(results[0])  # Prints summary info

# If you want to see detected classes and boxes:
for box in results[0].boxes:
    print(box)

# Show results
results[0].show()

# Save the detection result
results[0].save('output')  # Saves to 'output' folder