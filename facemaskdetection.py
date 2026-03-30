

import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, AveragePooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')


def parse_args():
    parser = argparse.ArgumentParser(description="Face Mask Detection Training")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Train/evaluate/save only and skip real-time webcam demo"
    )
    return parser.parse_args()


args = parse_args()

print("=" * 80)
print(" " * 20 + "FACE MASK DETECTION SYSTEM")
print("=" * 80)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================
# CONFIGURATION
# ============================================
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
CATEGORIES = ["with_mask", "without_mask"]
MODEL_NAME = "mask_detector_model.h5"

# Model parameters
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4

# ============================================
# PART 1: DATA LOADING
# ============================================

def load_dataset(dataset_path, categories):
    """Load and validate images from dataset"""
    data = []
    labels = []
    
    print("\n" + "="*80)
    print("STEP 1: LOADING DATASET")
    print("="*80)
    
    for category_idx, category in enumerate(categories):
        path = os.path.join(dataset_path, category)
        print(f"\nLoading: {category}")
        print(f"Path: {path}")
        
        if not os.path.exists(path):
            print(f"  ERROR: Path does not exist!")
            continue
        
        img_count = 0
        error_count = 0
        
        for img_name in os.listdir(path):
            try:
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                
                img_path = os.path.join(path, img_name)
                img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
                img_array = img_to_array(img)
                img_array = preprocess_input(img_array)
                
                data.append(img_array)
                labels.append(category_idx)
                img_count += 1
                
            except Exception as e:
                error_count += 1
        
        print(f"  ✓ Loaded: {img_count} images")
        if error_count > 0:
            print(f"  ✗ Failed: {error_count} images")
    
    return np.array(data), np.array(labels)

# ============================================
# PART 2: MODEL ARCHITECTURE
# ============================================

def create_model():
    """Create improved mask detection model"""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    )
    
    for layer in base_model.layers:
        layer.trainable = False
    
    head = base_model.output
    head = AveragePooling2D(pool_size=(7, 7))(head)
    head = Flatten(name="flatten")(head)
    head = Dense(256, activation="relu")(head)
    head = BatchNormalization()(head)
    head = Dropout(0.5)(head)
    head = Dense(128, activation="relu")(head)
    head = BatchNormalization()(head)
    head = Dropout(0.4)(head)
    head = Dense(2, activation="softmax")(head)
    
    model = Model(inputs=base_model.input, outputs=head)
    return model

# ============================================
# PART 3: TRAINING
# ============================================

print("\n")
print("="*80)
print("STARTING TRAINING PIPELINE...")
print("="*80)

# Load dataset
X, y = load_dataset(DATASET_PATH, CATEGORIES)

if len(X) == 0:
    print("\nERROR: No images loaded! Check dataset path.")
    exit()

print(f"\n{'='*80}")
print("DATASET SUMMARY")
print("="*80)
print(f"Total images: {X.shape[0]}")
print(f"With mask: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
print(f"Without mask: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")

# Visualize samples
print(f"\n{'='*80}")
print("STEP 2: VISUALIZING SAMPLES")
print("="*80)

plt.figure(figsize=(16, 8))
indices = np.random.choice(len(X), min(10, len(X)), replace=False)

for i, idx in enumerate(indices):
    plt.subplot(2, 5, i + 1)
    img = (X[idx] + 1) * 127.5
    plt.imshow(img.astype(np.uint8))
    plt.title(CATEGORIES[y[idx]], fontweight='bold')
    plt.axis('off')

plt.tight_layout()
plt.savefig('sample_images.png', dpi=150)
print("✓ Saved: sample_images.png")
plt.close()

# Split dataset
print(f"\n{'='*80}")
print("STEP 3: SPLITTING DATASET")
print("="*80)

y_encoded = to_categorical(y, num_classes=2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"Training: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Testing: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# Data augmentation
print(f"\n{'='*80}")
print("STEP 4: DATA AUGMENTATION")
print("="*80)

aug = ImageDataGenerator(
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest"
)
print("✓ Data augmentation configured")

# Build model
print(f"\n{'='*80}")
print("STEP 5: BUILDING MODEL")
print("="*80)

model = create_model()
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print(f"✓ Model built")
print(f"  Total parameters: {model.count_params():,}")

# Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

# Train
print(f"\n{'='*80}")
print("STEP 6: TRAINING MODEL")
print("="*80)
print(f"Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE}")
print("Training started...\n")

history = model.fit(
    aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    validation_data=(X_test, y_test),
    validation_steps=len(X_test) // BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\n✓ Training completed!")

# Plot history
print(f"\n{'='*80}")
print("STEP 7: PLOTTING TRAINING RESULTS")
print("="*80)

plt.figure(figsize=(16, 6))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2, marker='o')
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2, marker='s')
plt.title('Model Accuracy', fontweight='bold', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train', linewidth=2, marker='o')
plt.plot(history.history['val_loss'], label='Validation', linewidth=2, marker='s')
plt.title('Model Loss', fontweight='bold', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
print("✓ Saved: training_history.png")
plt.close()

final_train_acc = history.history['accuracy'][-1] * 100
final_val_acc = history.history['val_accuracy'][-1] * 100
print(f"Final Training Accuracy: {final_train_acc:.2f}%")
print(f"Final Validation Accuracy: {final_val_acc:.2f}%")

# Evaluate
print(f"\n{'='*80}")
print("STEP 8: EVALUATING MODEL")
print("="*80)

predictions = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
pred_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print("-"*80)
print(classification_report(true_classes, pred_classes, target_names=CATEGORIES))

accuracy = np.sum(pred_classes == true_classes) / len(true_classes) * 100
print(f"\n{'='*80}")
print(f"FINAL TEST ACCURACY: {accuracy:.2f}%")
print("="*80)

# Confusion matrix
cm = confusion_matrix(true_classes, pred_classes)

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix', fontweight='bold', fontsize=16)
plt.colorbar()

tick_marks = np.arange(len(CATEGORIES))
plt.xticks(tick_marks, CATEGORIES, fontsize=12)
plt.yticks(tick_marks, CATEGORIES, fontsize=12)

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=20, fontweight='bold')

plt.ylabel('True Label', fontsize=13)
plt.xlabel('Predicted Label', fontsize=13)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("\n✓ Saved: confusion_matrix.png")
plt.close()

# Save model
print(f"\n{'='*80}")
print("STEP 9: SAVING MODEL")
print("="*80)

model.save(MODEL_NAME)
print(f"✓ Model saved: {MODEL_NAME}")
print(f"  File size: {os.path.getsize(MODEL_NAME) / (1024*1024):.2f} MB")

# Test samples
print(f"\n{'='*80}")
print("STEP 10: TESTING PREDICTIONS")
print("="*80)

n_samples = min(6, len(X_test))
indices = np.random.choice(len(X_test), n_samples, replace=False)

plt.figure(figsize=(16, 10))

for i, idx in enumerate(indices):
    img = X_test[idx]
    true_label = CATEGORIES[np.argmax(y_test[idx])]
    
    img_batch = np.expand_dims(img, axis=0)
    prediction = model.predict(img_batch, verbose=0)[0]
    pred_label = CATEGORIES[np.argmax(prediction)]
    confidence = np.max(prediction) * 100
    
    with_mask_conf = prediction[0] * 100
    without_mask_conf = prediction[1] * 100
    
    plt.subplot(2, 3, i + 1)
    display_img = (img + 1) * 127.5
    plt.imshow(display_img.astype(np.uint8))
    
    color = 'green' if pred_label == true_label else 'red'
    title = f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)\n"
    title += f"[Mask: {with_mask_conf:.1f}% | No Mask: {without_mask_conf:.1f}%]"
    
    plt.title(title, color=color, fontweight='bold', fontsize=9)
    plt.axis('off')

plt.tight_layout()
plt.savefig('test_predictions.png', dpi=150)
print("✓ Saved: test_predictions.png")
plt.close()

frame_count = 0
screenshot_count = 0

# ============================================
# PART 4: REAL-TIME WEBCAM TESTING
# ============================================

if args.train_only:
    print(f"\n{'='*80}")
    print("STEP 11: WEBCAM DETECTION SKIPPED")
    print("="*80)
    print("Run without --train-only to start real-time webcam detection.")
else:
    print(f"\n{'='*80}")
    print("STEP 11: STARTING WEBCAM DETECTION")
    print("="*80)

    # Load face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # Start webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Trying alternate camera...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("ERROR: No camera found!")
            print("Training completed. Check generated files.")
            exit()

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n✓ Webcam started!")
    print("\nINSTRUCTIONS:")
    print("  - Green box = Wearing mask ✓")
    print("  - Red box = Not wearing mask ✗")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("-"*80 + "\n")

    prediction_buffer = []
    buffer_size = 5

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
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
                    face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
                    face_array = img_to_array(face_resized)
                    face_array = preprocess_input(face_array)
                    face_array = np.expand_dims(face_array, axis=0)
                    
                    prediction = model.predict(face_array, verbose=0)[0]
                    
                    # Smooth predictions
                    prediction_buffer.append(prediction)
                    if len(prediction_buffer) > buffer_size:
                        prediction_buffer.pop(0)
                    
                    avg_prediction = np.mean(prediction_buffer, axis=0)
                    
                    with_mask_conf = avg_prediction[0] * 100
                    without_mask_conf = avg_prediction[1] * 100
                    
                    if with_mask_conf > without_mask_conf:
                        confidence = with_mask_conf
                        color = (0, 255, 0)
                        label_text = "MASK ON"
                        bg_color = (0, 200, 0)
                    else:
                        confidence = without_mask_conf
                        color = (0, 0, 255)
                        label_text = "NO MASK"
                        bg_color = (0, 0, 200)
                    
                    # Draw rectangle
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                    
                    # Draw label
                    text = f"{label_text} {confidence:.1f}%"
                    detail = f"M:{with_mask_conf:.0f}% | NM:{without_mask_conf:.0f}%"
                    
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    (dw, dh), _ = cv2.getTextSize(detail, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    cv2.rectangle(frame, (x, y - th - dh - 20),
                                 (x + max(tw, dw) + 10, y), bg_color, -1)
                    
                    cv2.putText(frame, text, (x + 5, y - dh - 12),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.putText(frame, detail, (x + 5, y - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                except Exception as e:
                    pass
            
            # Add info
            cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.putText(frame, "Press 'q' to quit | 's' to screenshot",
                       (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Face Mask Detection [REAL-TIME]', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"screenshot_{screenshot_count}.png"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

# ============================================
# FINAL SUMMARY
# ============================================

print(f"\n{'='*80}")
print("COMPLETE! SESSION SUMMARY")
print("="*80)
print(f"✓ Model trained with {accuracy:.2f}% accuracy")
print(f"✓ Total frames processed: {frame_count}")
print(f"✓ Screenshots saved: {screenshot_count}")
print(f"\n✓ Generated files:")
print(f"  - {MODEL_NAME}")
print(f"  - sample_images.png")
print(f"  - training_history.png")
print(f"  - confusion_matrix.png")
print(f"  - test_predictions.png")
print("="*80)
print("THANK YOU FOR USING FACE MASK DETECTION SYSTEM!")
print("="*80)