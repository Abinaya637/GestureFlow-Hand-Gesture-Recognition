import cv2
import mediapipe as mp
import pyautogui
import time
from collections import deque
from pathlib import Path
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe Tasks setup
hand_model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
base_options = mp_python.BaseOptions(model_asset_path=str(hand_model_path))
hand_options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
)
hands = vision.HandLandmarker.create_from_options(hand_options)

cap = cv2.VideoCapture(0)

# Keep separate swipe histories for each detected hand.
positions_by_hand = {}

last_action_times = {}
cooldown = 1.0  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = hands.detect_for_video(mp_image, int(time.monotonic() * 1000))

    detected_hands = set()
    if results.hand_landmarks:
        for hand_index, hand_landmarks in enumerate(results.hand_landmarks):
            handedness = results.handedness[hand_index][0].category_name
            detected_hands.add(handedness)
            positions = positions_by_hand.setdefault(handedness, deque(maxlen=10))

            for point in hand_landmarks:
                cv2.circle(frame, (int(point.x * frame.shape[1]), int(point.y * frame.shape[0])), 3, (0, 255, 0), -1)

            # Index finger tip (ID = 8)
            h, w, _ = frame.shape
            x = int(hand_landmarks[8].x * w)

            positions.append(x)

            # Check swipe when we have enough history
            if len(positions) == positions.maxlen:
                dx = positions[-1] - positions[0]  # movement across frames

                last_action_time = last_action_times.get(handedness, 0)
                if abs(dx) > 120 and (time.time() - last_action_time > cooldown):
                    if dx > 0:  # Swipe Right
                        pyautogui.press("right")
                        cv2.putText(frame, "Swipe Right", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    else:  # Swipe Left
                        pyautogui.press("left")
                        cv2.putText(frame, "Swipe Left", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                    last_action_times[handedness] = time.time()
                    positions.clear()  # reset after successful swipe

    for handedness in positions_by_hand.keys() - detected_hands:
        positions_by_hand[handedness].clear()

    cv2.imshow("Strict Swipe Detection - Press Q to Quit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

