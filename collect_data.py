# collect_data.py (restart version)
import cv2, mediapipe as mp, argparse, time, csv, os
import numpy as np

mp_hands = mp.solutions.hands

def extract_normalized_landmarks(hand_landmarks, w, h):
    pts = [(lm.x * w, lm.y * h) for lm in hand_landmarks.landmark]
    wrist = pts[0]
    mid_mcp = pts[9]
    scale = np.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1])
    if scale < 10:
        return None
    feat = []
    for (x, y) in pts:
        feat.append((x - wrist[0]) / scale)
        feat.append((y - wrist[1]) / scale)
    return feat

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--out", default="dataset.csv")
    parser.add_argument("--overwrite", action="store_true",
                        help="Start fresh dataset file")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    out_file = args.out
    header_needed = (not os.path.exists(out_file)) or args.overwrite
    if args.overwrite and os.path.exists(out_file):
        os.remove(out_file)

    cap = cv2.VideoCapture(args.device)
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    print(f"Collecting {args.samples} samples for '{args.label}'...")
    for i in range(3, 0, -1):
        print("Starting in", i)
        time.sleep(1)

    count = 0
    with open(out_file, "a", newline="") as f:
        writer = csv.writer(f)
        if header_needed:
            header = []
            for i in range(21):
                header += [f"x{i}", f"y{i}"]
            header.append("label")
            writer.writerow(header)

        while cap.isOpened() and count < args.samples:
            ret, frame = cap.read()
            if not ret:
                break
            h, w, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(frame_rgb)

            cv2.putText(frame, f"Label: {args.label}  Count: {count}/{args.samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0]
                feat = extract_normalized_landmarks(lm, w, h)
                if feat is not None:
                    writer.writerow(feat + [args.label])
                    count += 1

            cv2.imshow("Collect Data - Press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Done: Collected {count} samples for {args.label}")

if __name__ == "__main__":
    main()

