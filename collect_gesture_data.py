# collect_gesture_data.py
import cv2, mediapipe as mp, pandas as pd, time
from pathlib import Path
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from utils import extract_normalized_landmarks

# ------------------------- SETTINGS -------------------------
gestures = ["IndexFinger", "MiddleFinger", "RingFinger", "LittleFinger"]
samples_per_gesture = 200  # Adjust how many samples you want per gesture

hand_model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
if not hand_model_path.exists():
    raise FileNotFoundError(f"Hand landmark model not found: {hand_model_path}")

hand_options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
)
hands = vision.HandLandmarker.create_from_options(hand_options)

# ------------------------- MAIN LOOP -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    hands.close()
    raise RuntimeError(
        "Could not open webcam at camera index 0. Close other apps using the "
        "camera, check Windows camera permissions, or try another camera index."
    )

try:
    for gesture_label in gestures:
        print(f"\nCollect samples for: {gesture_label}")
        print("Press 'q' to stop collecting this gesture.\n")

        data = []
        collected = 0

        while collected < samples_per_gesture:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError(
                    "Webcam opened but failed to provide a frame. Check that "
                    "the camera is connected and not being used by another app."
                )

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            res = hands.detect_for_video(mp_image, time.monotonic_ns() // 1_000_000)

            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                feat = extract_normalized_landmarks(lm, frame.shape[1], frame.shape[0])
                if feat is not None:
                    data.append([feat, gesture_label])
                    collected += 1
                    cv2.putText(frame, f"Collected: {collected}/{samples_per_gesture}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"Show gesture: {gesture_label}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow(f"Collecting {gesture_label}", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        df = pd.DataFrame(data, columns=["landmarks", "label"])
        df.to_csv(f"{gesture_label}_data.csv", index=False)
        print(f"Saved {collected} samples for {gesture_label} as {gesture_label}_data.csv")
finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
