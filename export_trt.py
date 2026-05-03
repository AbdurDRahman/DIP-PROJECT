from ultralytics import YOLO

# This will automatically download the standard, pre-trained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Export to TensorRT format using your GPU
model.export(format="engine", device=0, half=True)