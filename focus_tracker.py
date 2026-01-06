import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque


# ==============================
# CONFIGURATION
# ==============================
SAMPLE_INTERVAL = 5        # seconds
WINDOW_DURATION = 60       # seconds
ALERT_THRESHOLD = 30       # percent

WINDOW_SIZE = WINDOW_DURATION // SAMPLE_INTERVAL

# ==============================
# INITIALIZATION
# ==============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)



cap = cv2.VideoCapture(0)

focus_window = deque(maxlen=WINDOW_SIZE)
last_sample_time = time.time()

# ==============================
# HELPER FUNCTIONS
# ==============================

def eye_aspect_ratio(eye_points):
    """Calculate EAR (Eye Aspect Ratio)"""
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_focus_score(landmarks, w, h):
    """
    Returns focus score between 0 and 1
    """
    # LEFT eye landmarks (MediaPipe)
    left_eye_ids = [33, 160, 158, 133, 153, 144]

    eye = []
    for idx in left_eye_ids:
        lm = landmarks[idx]
        eye.append(np.array([lm.x * w, lm.y * h]))

    eye = np.array(eye)
    ear = eye_aspect_ratio(eye)

    # Thresholds
    EYE_OPEN_THRESHOLD = 0.20

    eye_open_score = 1.0 if ear > EYE_OPEN_THRESHOLD else 0.0

    # Gaze estimation (iris position)
    iris = landmarks[468]
    iris_x = iris.x

    if 0.45 < iris_x < 0.55:
        gaze_score = 1.0
    else:
        gaze_score = 0.0

    # Head stability (nose position)
    nose = landmarks[1].x
    head_score = 1.0 if 0.45 < nose < 0.55 else 0.0

    # Weighted focus score
    focus_score = (
        0.4 * gaze_score +
        0.4 * eye_open_score +
        0.2 * head_score
    )

    return focus_score


def calculate_focus_percentage():
    if not focus_window:
        return 100
    return (sum(focus_window) / len(focus_window)) * 100


def trigger_alert(focus_percent):
    print(f"\n🚨 ALERT! Focus dropped to {focus_percent:.2f}% 🚨\n")


# ==============================
# MAIN LOOP
# ==============================
print("▶ Focus Tracking Started (Press 'q' to quit)\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    h, w, _ = frame.shape

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

        current_time = time.time()

        if current_time - last_sample_time >= SAMPLE_INTERVAL:
            score = get_focus_score(landmarks, w, h)
            focus_window.append(score)

            focus_percent = calculate_focus_percentage()

            print(
                f"Time Sampled | "
                f"Score: {score:.2f} | "
                f"Focus %: {focus_percent:.2f}"
            )

            if focus_percent < ALERT_THRESHOLD:
                trigger_alert(focus_percent)

            last_sample_time = current_time

    # UI overlay
    focus_percent = calculate_focus_percentage()
    cv2.putText(
        frame,
        f"Focus: {focus_percent:.1f}%",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255) if focus_percent < ALERT_THRESHOLD else (0, 255, 0),
        2
    )

    cv2.imshow("Focus Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
