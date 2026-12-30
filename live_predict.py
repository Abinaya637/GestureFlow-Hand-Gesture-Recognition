# live_predict.py
import cv2, mediapipe as mp, joblib, time, pyautogui, platform
import numpy as np
from pathlib import Path
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from utils import extract_normalized_landmarks
from PIL import ImageGrab
import datetime, csv
import tkinter as tk
from tkinter import messagebox
from collections import Counter, deque

# Optional libraries
brightness_import_error = None
try:
    import screen_brightness_control as sbc
except Exception as exc:
    sbc = None
    brightness_import_error = exc

# Windows volume control
if platform.system() == "Windows":
    try:
        from pycaw.pycaw import AudioUtilities
        audio_import_error = None
    except Exception as exc:
        AudioUtilities = None
        audio_import_error = exc
else:
    AudioUtilities = None
    audio_import_error = RuntimeError("System mute control is available only on Windows.")

# ------------------------- FUNCTIONS -------------------------
def show_notification(message):
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Gesture Control", message)
    root.destroy()

def log_gesture(label, action):
    with open("gesture_log.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.datetime.now(), label, action])

def get_active_window():
    if platform.system() == "Windows":
        try:
            import win32gui
            window = win32gui.GetForegroundWindow()
            return win32gui.GetWindowText(window).lower()
        except ImportError:
            return ""
    return ""

def send_media_key(key):
    if platform.system() == "Windows":
        try:
            import ctypes

            key_codes = {
                "playpause": 0xB3,
                "nexttrack": 0xB0,
                "prevtrack": 0xB1,
                "volumeup": 0xAF,
                "volumedown": 0xAE,
            }
            key_code = key_codes[key.lower()]
            ctypes.windll.user32.keybd_event(key_code, 0, 0, 0)
            ctypes.windll.user32.keybd_event(key_code, 0, 2, 0)
            return True
        except Exception as exc:
            print(f"Could not send media key {key}: {exc}")
            return False
    try:
        pyautogui.press(key)
        return True
    except Exception as exc:
        print(f"Could not send media key {key}: {exc}")
        return False


def change_volume(up=True, step=5):
    endpoint_error = None
    if AudioUtilities is not None:
        try:
            volume = AudioUtilities.GetSpeakers().EndpointVolume
            current = volume.GetMasterVolumeLevelScalar()
            new = min(max(current + (step / 100 if up else -step / 100), 0.0), 1.0)
            volume.SetMasterVolumeLevelScalar(new, None)
            return True
        except Exception as exc:
            endpoint_error = exc

    media_key = "volumeup" if up else "volumedown"
    if platform.system() == "Windows" and send_media_key(media_key):
        if endpoint_error is not None:
            print(f"Endpoint volume control failed; used the media key instead: {endpoint_error}")
        return True

    if endpoint_error is not None:
        print(f"Could not change system volume through endpoint or media key: {endpoint_error}")
    return False

def set_system_mute(muted):
    if AudioUtilities is None:
        print(f"Cannot change system mute: {audio_import_error}")
        return False
    try:
        volume = AudioUtilities.GetSpeakers().EndpointVolume
        volume.SetMute(muted, None)
        return True
    except Exception as exc:
        print(f"Could not change system mute: {exc}")
        return False

def change_brightness(up=True, step=10):
    if sbc is None:
        print(
            "Cannot change brightness: screen_brightness_control is unavailable "
            f"({brightness_import_error})."
        )
        return False
    try:
        current = sbc.get_brightness(display=0)[0]
        new = min(max(current + (step if up else -step), 0), 100)
        sbc.set_brightness(new)
        actual = sbc.get_brightness(display=0)[0]
        if actual == current and new != current:
            raise RuntimeError(
                f"Brightness stayed at {actual}% after requesting {new}%."
            )
        return True
    except Exception as exc:
        print(f"Could not change screen brightness: {exc}")
        return False

def overlay_icon(frame, icon_path, x=10, y=50):
    icon = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
    if icon is None:
        return
    h, w, _ = icon.shape
    alpha_icon = icon[:, :, 3] / 255.0
    for c in range(3):
        frame[y:y+h, x:x+w, c] = (alpha_icon * icon[:, :, c] +
                                  (1-alpha_icon) * frame[y:y+h, x:x+w, c])

# ------------------------- LOAD MODEL -------------------------q
model_dir = Path(__file__).resolve().parent / "models"
model_data = joblib.load(model_dir / "gesture_model.joblib")
model = model_data["model"]
scaler = model_data["scaler"]
label_encoder = joblib.load(model_dir / "label_encoder.joblib")

# MediaPipe hand detection
hand_model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
if not hand_model_path.exists():
    raise FileNotFoundError(
        f"Hand landmark model not found: {hand_model_path}. "
        "Download hand_landmarker.task into the gesture_control/models folder."
    )

base_options = mp_python.BaseOptions(model_asset_path=str(hand_model_path))
hand_options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
)
hands = vision.HandLandmarker.create_from_options(hand_options)

# ------------------------- MAIN LOOP -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap.release()
    raise RuntimeError(
        "Could not open the webcam at camera index 0. Close other apps using "
        "the camera, check Windows camera permissions, or update the camera index."
    )
last_action_time = 0
cooldown = 1.0
gesture_counts = {}
prediction_history = deque(maxlen=7)
last_action_label = None
no_hand_frames = 0
last_action_status = "Waiting for a recognized gesture"

while True:
    ret, frame = cap.read()
    if not ret:
        waiting_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(waiting_frame, "Waiting for webcam...", (30, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("Live Gesture Recognition - Demo Ready", waiting_frame)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
        continue
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    res = hands.detect_for_video(mp_image, int(time.monotonic() * 1000))
    label_text = "No Hand"

    if res.hand_landmarks:
        no_hand_frames = 0
        lm = res.hand_landmarks[0]
        for point in lm:
            cv2.circle(frame, (int(point.x * w), int(point.y * h)), 3, (0, 255, 0), -1)
        feat = extract_normalized_landmarks(lm, w, h)

        if feat is not None:
            X = scaler.transform([feat])
            probabilities = model.predict_proba(X)[0]
            ranked_predictions = np.argsort(probabilities)
            best_index = int(ranked_predictions[-1])
            confidence = float(probabilities[best_index])
            margin = confidence - float(probabilities[ranked_predictions[-2]])
            label = label_encoder.inverse_transform(
                [model.classes_[best_index]]
            )[0]
            prediction_history.append(
                label if confidence >= 0.55 and margin >= 0.15 else None
            )
            stable_label = None
            confident_predictions = [
                prediction for prediction in prediction_history
                if prediction is not None
            ]
            if len(prediction_history) == prediction_history.maxlen and confident_predictions:
                most_common_label, count = Counter(confident_predictions).most_common(1)[0]
                if count >= 5:
                    stable_label = most_common_label
            label_text = stable_label or "Hold gesture steady..."
            gesture_counts[label] = gesture_counts.get(label, 0) + 1

            if (stable_label and stable_label != last_action_label
                    and time.time() - last_action_time > cooldown):
                label = stable_label
                active_window = get_active_window()
                action_desc = ""

                # ---------- GESTURE ACTIONS ----------
                if label == "OpenPalm":
                    pyautogui.press("f5"); action_desc="Refresh"
                elif label == "Fist":
                    if send_media_key("playpause"):
                        action_desc = "Media Play/Pause"
                    else:
                        action_desc = "Media Play/Pause failed; check console"
                elif label == "Peace":
                    pyautogui.press("esc"); action_desc="Escape"
                elif label == "ThumbsUp":
                    pyautogui.press("right"); action_desc="Next"
                elif label == "ThumbsDown":
                    pyautogui.press("left"); action_desc="Previous"
                elif label == "ZoomIn":
                    pyautogui.keyDown('ctrl'); pyautogui.press('='); pyautogui.keyUp('ctrl'); action_desc="Zoom In"
                elif label == "ZoomOut":
                    pyautogui.keyDown('ctrl'); pyautogui.press('-'); pyautogui.keyUp('ctrl'); action_desc="Zoom Out"
                elif label == "Mute":
                    if "zoom" in active_window:
                        pyautogui.hotkey("alt", "a"); action_desc = "Zoom Mute"
                    elif "meet" in active_window:
                        pyautogui.hotkey("ctrl", "d"); action_desc = "Meet Mute"
                    else:
                        pyautogui.press("m"); action_desc = "Mute Toggle"
                    overlay_icon(frame, "mute_icon.png")
                elif label == "ThreeFingers":
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"screenshot_{timestamp}.png"
                    ImageGrab.grab().save(filename)
                    show_notification(f"📸 Screenshot saved as {filename}")
                    overlay_icon(frame, "screenshot_icon.png"); action_desc="Screenshot"
                elif label == "IndexFinger":
                    if change_volume(up=True):
                        action_desc = "Volume Up"
                    else:
                        action_desc = "Volume Up failed; check console"
                    overlay_icon(frame, "volume_up.png")
                elif label == "MiddleFinger":
                    if change_volume(up=False):
                        action_desc = "Volume Down"
                    else:
                        action_desc = "Volume Down failed; check console"
                    overlay_icon(frame, "volume_down.png")
                elif label == "RingFinger":
                    if change_brightness(up=True):
                        action_desc = "Brightness Up"
                    else:
                        action_desc = "Brightness Up failed; check console"
                    overlay_icon(frame, "brightness_up.png")
                elif label == "LittleFinger":
                    if change_brightness(up=False):
                        action_desc = "Brightness Down"
                    else:
                        action_desc = "Brightness Down failed; check console"
                    overlay_icon(frame, "brightness_down.png")

                log_gesture(label, action_desc)
                last_action_time = time.time()
                last_action_label = stable_label
                last_action_status = f"{label} -> {action_desc or 'No action mapped'}"
    else:
        prediction_history.clear()
        no_hand_frames += 1
        if no_hand_frames >= 10:
            last_action_label = None

    # ---------- DISPLAY ----------
    color = (0, 255, 0)
    if label_text in ["Mute","ThreeFingers"]:
        color = (0,0,255)
    elif label_text in ["IndexFinger","MiddleFinger","RingFinger","LittleFinger"]:
        color = (255,0,0)

    cv2.putText(frame, f"Detected: {label_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Last action: {last_action_status}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    # Gesture frequency bar
    start_y = 90
    for i,(g,count) in enumerate(gesture_counts.items()):
        cv2.putText(frame, f"{g}: {count}", (10, start_y+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.rectangle(frame, (120,start_y+i*25-15), (120+min(count*5,200), start_y+i*25+5), (0,255,0), -1)

    cv2.imshow("Live Gesture Recognition - Demo Ready", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
