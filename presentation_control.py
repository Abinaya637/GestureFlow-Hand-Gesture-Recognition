import math
import time
from pathlib import Path
from typing import Optional, Protocol, Sequence

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class Landmark(Protocol):
    x: float
    y: float


DWELL_SECONDS = 1.0
WINDOW_NAME = "Two-Hand Presentation Control"


def _distance(first: Landmark, second: Landmark) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)


def classify_hand(landmarks: Sequence[Landmark]) -> Optional[str]:
    if len(landmarks) < 21:
        return None

    wrist = landmarks[0]
    palm_scale = _distance(wrist, landmarks[9])
    if palm_scale <= 1e-6:
        return None

    finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
    finger_ratios = [
        _distance(wrist, landmarks[tip]) / _distance(wrist, landmarks[pip])
        for tip, pip in finger_pairs
    ]

    if all(ratio >= 1.12 for ratio in finger_ratios):
        thumb_spread = _distance(landmarks[4], landmarks[5]) / palm_scale
        if thumb_spread >= 0.35:
            return "open"

    if all(ratio <= 1.05 for ratio in finger_ratios):
        return "fist"

    return None


def classify_two_hands(hand_landmarks: Sequence[Sequence[Landmark]]) -> Optional[str]:
    if len(hand_landmarks) != 2:
        return None

    gestures = [classify_hand(landmarks) for landmarks in hand_landmarks]
    if gestures[0] == gestures[1] and gestures[0] in ("open", "fist"):
        return gestures[0]
    return None


def main() -> None:
    hand_model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    if not hand_model_path.is_file():
        raise FileNotFoundError(f"Hand landmark model not found: {hand_model_path}")

    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
    )
    hands = vision.HandLandmarker.create_from_options(hand_options)
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        hands.close()
        raise RuntimeError(
            "Could not open webcam 0. Close other apps using the camera and "
            "check Windows camera permissions."
        )

    candidate: Optional[str] = None
    candidate_since = 0.0
    triggered_gesture: Optional[str] = None
    feedback = ""
    feedback_until = 0.0

    print("Show both open palms for 1 second to start (F5).")
    print("Show both fists for 1 second to end (Esc). Press Q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam stopped returning frames.")

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = hands.detect_for_video(
                image, int(time.monotonic() * 1000)
            )

            now = time.monotonic()
            pose = classify_two_hands(results.hand_landmarks or [])
            if pose is None:
                candidate = None
                candidate_since = 0.0
                triggered_gesture = None
            else:
                if pose != candidate:
                    candidate = pose
                    candidate_since = now

                if (
                    now - candidate_since >= DWELL_SECONDS
                    and pose != triggered_gesture
                ):
                    if pose == "open":
                        pyautogui.press("f5")
                        feedback = "Presentation start command sent (F5)"
                    else:
                        pyautogui.press("esc")
                        feedback = "Presentation end command sent (Esc)"
                    feedback_until = now + 2.0
                    triggered_gesture = pose

            if results.hand_landmarks:
                for landmarks in results.hand_landmarks:
                    for point in landmarks:
                        cv2.circle(
                            frame,
                            (int(point.x * width), int(point.y * height)),
                            3,
                            (0, 255, 0),
                            -1,
                        )

            if pose is None:
                status = (
                    "Show both hands: open palms to start, fists to end"
                    if len(results.hand_landmarks or []) != 2
                    else "Hold both hands in the same pose"
                )
            elif now - candidate_since < DWELL_SECONDS:
                remaining = DWELL_SECONDS - (now - candidate_since)
                action = "start" if pose == "open" else "end"
                status = f"Both hands detected - hold to {action}: {remaining:.1f}s"
            elif feedback and now < feedback_until:
                status = feedback
            else:
                status = "Pose recognized - release both hands to re-arm"

            cv2.putText(
                frame,
                status,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Open palms: start (F5) | Fists: end (Esc) | Q: quit",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
