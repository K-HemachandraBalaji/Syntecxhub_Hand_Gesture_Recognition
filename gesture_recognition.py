import cv2
import numpy as np


def classify_gesture(finger_count: int) -> tuple[str, str]:
    """Map detected finger count to a gesture label and demo action."""
    if finger_count == 0:
        return "Fist", "Mute / Pause Demo"
    if finger_count == 1:
        return "Pointing / Thumbs Up", "Next / Volume Up Demo"
    if finger_count in (4, 5):
        return "Open Palm", "Play / Reset Demo"
    return f"{finger_count} Fingers", "Custom Action Demo"


def detect_fingers(hand_roi: np.ndarray) -> tuple[int, np.ndarray]:
    """Estimate extended finger count inside a hand region of interest."""
    hsv = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([20, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = hand_roi.copy()

    if not contours:
        return 0, vis

    max_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_contour) < 3000:
        return 0, vis

    cv2.drawContours(vis, [max_contour], -1, (0, 255, 0), 2)

    hull_indices = cv2.convexHull(max_contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) <= 3:
        return 0, vis

    defects = cv2.convexityDefects(max_contour, hull_indices)
    if defects is None:
        return 0, vis

    finger_gaps = 0
    for i in range(defects.shape[0]):
        start_idx, end_idx, far_idx, depth = defects[i, 0]
        start = tuple(max_contour[start_idx][0])
        end = tuple(max_contour[end_idx][0])
        far = tuple(max_contour[far_idx][0])

        # Filter out shallow noise dents using triangle geometry
        a = np.linalg.norm(np.array(end) - np.array(start))
        b = np.linalg.norm(np.array(far) - np.array(start))
        c = np.linalg.norm(np.array(end) - np.array(far))

        if b * c == 0:
            continue

        angle = np.arccos(np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1.0, 1.0))
        if angle <= np.pi / 2 and depth > 8000:
            finger_gaps += 1
            cv2.circle(vis, far, 5, (0, 0, 255), -1)

    fingers = min(5, finger_gaps + 1) if finger_gaps > 0 else 0
    return fingers, vis


def run_webcam_demo(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: Unable to access webcam.")
        return

    print("Place your hand inside the green box. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        x1, y1 = int(width * 0.55), int(height * 0.15)
        x2, y2 = int(width * 0.90), int(height * 0.65)

        roi = frame[y1:y2, x1:x2]
        fingers, processed_roi = detect_fingers(roi)
        gesture_name, action_name = classify_gesture(fingers)

        frame[y1:y2, x1:x2] = processed_roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)

        cv2.putText(
            frame,
            f"Gesture: {gesture_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Action: {action_name}",
            (20, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            "Press 'q' to quit",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (200, 200, 200),
            2,
        )

        cv2.imshow("Hand Gesture Recognition Demo", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_demo()
