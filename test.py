from ml.models.yolo_detector import YOLODetector
# Initialize
detector = YOLODetector()
# Detect
import cv2
image = cv2.imread(r"C:\Users\Sathi\OneDrive\Pictures\WhatsApp Image 2025-12-31 at 3.04.06 PM.jpeg")
detections = detector.detect(image)
for det in detections:
    print(f"Detected {det['waste_class']} with {det['confidence']:.2f} confidence")