

import cv2
import numpy as np
import os

# Import TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    print(f"[INFO] TensorFlow {tf.__version__} loaded successfully")
except:
    print("[ERROR] TensorFlow not installed!")
    exit()


MODEL_FILE = "models/face_mask_model.h5"
IMG_SIZE = 128

print("\n" + "="*60)
print("FACE MASK DETECTION - LIVE SYSTEM")
print("="*60)

# Load face detector
print("\n[STEP 1] Loading face detector...")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if face_cascade.empty():
    print("[ERROR] Could not load face detector!")
    exit()
print("[SUCCESS] Face detector loaded!")

# Load trained model
print("\n[STEP 2] Loading mask detection model...")
if not os.path.exists(MODEL_FILE):
    print(f"[ERROR] Model file not found: {MODEL_FILE}")
    print("\nYou need to train the model first!")
    print("Run this command: python train_universal.py")
    exit()

try:
    model = keras.models.load_model(MODEL_FILE)
    print("[SUCCESS] Model loaded successfully!")
except Exception as e:
    print(f"[ERROR] Could not load model: {e}")
    exit()

# Open webcam
print("\n[STEP 3] Starting webcam...")
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("[ERROR] Could not open webcam!")
    print("Make sure your webcam is connected and not in use by another program")
    exit()

# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("[SUCCESS] Webcam started!")
print("\n" + "="*60)
print("CONTROLS:")
print("  Q - Quit")
print("  S - Save Screenshot")
print("="*60 + "\n")

screenshot_num = 0

# Main detection loop
while True:
    # Read frame from webcam
    success, frame = camera.read()
    
    if not success:
        print("[ERROR] Failed to read from webcam")
        break
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )
    
    # Process each detected face
    for (x, y, w, h) in faces:
        
        face = frame[y:y+h, x:x+w]
        
        # Preprocess for model
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
        face_normalized = face_resized.astype("float32") / 255.0
        face_input = np.expand_dims(face_normalized, axis=0)
        
    
        prediction = model.predict(face_input, verbose=0)[0][0]
        
        
        if prediction < 0.5:
            # With mask
            label = "MASK"
            color = (0, 255, 0)  # Green
            confidence = (1 - prediction) * 100
        else:
            # Without mask
            label = "NO MASK"
            color = (0, 0, 255)  # Red
            confidence = prediction * 100
        
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        
        text = f"{label}: {confidence:.1f}%"
        
        
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x, y-40), (x+text_width+10, y), color, cv2.FILLED)
        
        
        cv2.putText(frame, text, (x+5, y-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show detection count
    info = f"Faces: {len(faces)} | Press 'Q' to quit, 'S' for screenshot"
    cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    

    cv2.imshow("Face Mask Detection", frame)
    
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q') or key == ord('Q'):
        print("\n[INFO] Quitting...")
        break
    elif key == ord('s') or key == ord('S'):
        screenshot_num += 1
        filename = f"screenshot_{screenshot_num}.jpg"
        cv2.imwrite(filename, frame)
        print(f"[INFO] Screenshot saved: {filename}")

camera.release()
cv2.destroyAllWindows()
print("[INFO] Camera closed. Goodbye!")