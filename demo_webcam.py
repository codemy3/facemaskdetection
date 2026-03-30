

import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print(" " * 20 + "FACE MASK DETECTION - DEMO")
print("=" * 80)

# Configuration
IMG_SIZE = 224
CATEGORIES = ["with_mask", "without_mask"]
MODEL_PATH = "mask_detector_model.h5"

# Load trained model
print("\nLoading trained model...")
try:
    model = load_model(MODEL_PATH)
    print("✓ Model loaded successfully!")
    print(f"  Model: {MODEL_PATH}")
except Exception as e:
    print(f"✗ ERROR: Could not load model - {e}")
    print("  Please run training first!")
    exit()

# Load face detector
print("\nInitializing face detector...")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
print("✓ Face detector loaded!")

# Start webcam
print("\nStarting webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("✗ ERROR: No camera found!")
        exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✓ Webcam started!")
print("\n" + "=" * 80)
print("DEMO STARTED - REAL-TIME MASK DETECTION")
print("=" * 80)
print("\nControls:")
print("  - Press 'q' to quit")
print("  - Press 's' to save screenshot")
print("\nLegend:")
print("  - GREEN box = Wearing mask ✓")
print("  - RED box = Not wearing mask ✗")
print("\n" + "-" * 80)

frame_count = 0
screenshot_count = 0
prediction_buffer = []
buffer_size = 5

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        frame = cv2.flip(frame, 1)  # Mirror effect
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(50, 50),
            maxSize=(400, 400)
        )
        
        for (x, y, w, h) in faces:
            # Add padding
            padding = 20
            y1 = max(0, y - padding)
            y2 = min(frame.shape[0], y + h + padding)
            x1 = max(0, x - padding)
            x2 = min(frame.shape[1], x + w + padding)
            
            face = frame[y1:y2, x1:x2]
            
            if face.size == 0:
                continue
            
            try:
                # Preprocess
                face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
                face_array = img_to_array(face_resized)
                face_array = preprocess_input(face_array)
                face_array = np.expand_dims(face_array, axis=0)
                
                # Predict
                prediction = model.predict(face_array, verbose=0)[0]
                
                # Smooth predictions
                prediction_buffer.append(prediction)
                if len(prediction_buffer) > buffer_size:
                    prediction_buffer.pop(0)
                
                avg_prediction = np.mean(prediction_buffer, axis=0)
                
                with_mask_conf = avg_prediction[0] * 100
                without_mask_conf = avg_prediction[1] * 100
                
                # Determine result
                if with_mask_conf > without_mask_conf:
                    label_text = "MASK ON"
                    color = (0, 255, 0)  # Green
                    bg_color = (0, 200, 0)
                    confidence = with_mask_conf
                else:
                    label_text = "NO MASK"
                    color = (0, 0, 255)  # Red
                    bg_color = (0, 0, 200)
                    confidence = without_mask_conf
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Prepare text
                text = f"{label_text} {confidence:.1f}%"
                detail = f"Mask:{with_mask_conf:.0f}% | No Mask:{without_mask_conf:.0f}%"
                
                # Get text sizes
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                (dw, dh), _ = cv2.getTextSize(detail, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Draw background
                cv2.rectangle(frame, (x, y - th - dh - 25),
                             (x + max(tw, dw) + 15, y), bg_color, -1)
                
                # Draw text
                cv2.putText(frame, text, (x + 5, y - dh - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                
                cv2.putText(frame, detail, (x + 5, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                
            except Exception as e:
                pass
        
        # Add overlays
        cv2.putText(frame, "FACE MASK DETECTION SYSTEM", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.putText(frame, f"Detected Faces: {len(faces)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.putText(frame, "Press 'q' to quit | 's' for screenshot",
                   (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Show frame
        cv2.imshow('Face Mask Detection - DEMO', frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n✓ Demo stopped by user")
            break
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"demo_screenshot_{screenshot_count}.png"
            cv2.imwrite(filename, frame)
            print(f"✓ Screenshot saved: {filename}")

except KeyboardInterrupt:
    print("\n✓ Demo interrupted")
except Exception as e:
    print(f"\n✗ Error: {e}")
finally:
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 80)
    print("DEMO COMPLETED")
    print("=" * 80)
    print(f"Total frames shown: {frame_count}")
    print(f"Screenshots saved: {screenshot_count}")
    print("=" * 80)