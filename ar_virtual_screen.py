import cv2
import mediapipe as mp
import numpy as np
import time

# =========================================
# AR FACE SCREEN - REFERENCE VIDEO PROJECT
# =========================================

WIDTH = 1280
HEIGHT = 720

PANEL_W = 800
PANEL_H = 450

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

previous_corners = None
SMOOTHING = 0.30

CYAN = (255, 240, 0)
ORANGE = (0, 120, 255)
PURPLE = (220, 50, 255)


# =========================================
# SMOOTH HAND MOVEMENT
# =========================================

def smooth_points(current, previous):

    if previous is None:
        return current.copy()

    return (
        previous * (1 - SMOOTHING)
        + current * SMOOTHING
    )


# =========================================
# FIND FOUR CORNERS USING TWO HANDS
# =========================================

def get_screen_corners(results, width, height):

    if results.multi_hand_landmarks is None:
        return None

    if len(results.multi_hand_landmarks) < 2:
        return None

    hand_points = []

    for hand in results.multi_hand_landmarks:

        thumb = hand.landmark[4]
        index = hand.landmark[8]
        wrist = hand.landmark[0]

        p1 = np.array([
            thumb.x * width,
            thumb.y * height
        ])

        p2 = np.array([
            index.x * width,
            index.y * height
        ])

        hand_points.append({
            "wrist_x": wrist.x * width,
            "points": [p1, p2]
        })

    hand_points.sort(key=lambda h: h["wrist_x"])

    left = sorted(
        hand_points[0]["points"],
        key=lambda p: p[1]
    )

    right = sorted(
        hand_points[1]["points"],
        key=lambda p: p[1]
    )

    corners = np.array([
        left[0],
        right[0],
        right[1],
        left[1]
    ], dtype=np.float32)

    area = abs(cv2.contourArea(corners))

    if area < 12000:
        return None

    return corners


# =========================================
# GET FACE CROP AND MESH
# =========================================

def get_face_panel(frame, face_results, mode):

    if not face_results.multi_face_landmarks:
        return None

    face = face_results.multi_face_landmarks[0]

    h, w = frame.shape[:2]

    points = np.array([
        [lm.x * w, lm.y * h]
        for lm in face.landmark
    ], dtype=np.float32)

    x1 = max(0, int(points[:, 0].min() - 65))
    y1 = max(0, int(points[:, 1].min() - 75))
    x2 = min(w, int(points[:, 0].max() + 65))
    y2 = min(h, int(points[:, 1].max() + 75))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    panel = cv2.resize(
        crop,
        (PANEL_W, PANEL_H)
    )

    # Map face landmarks onto the panel
    face_points = []

    for px, py in points:

        sx = int((px - x1) * PANEL_W / (x2 - x1))
        sy = int((py - y1) * PANEL_H / (y2 - y1))

        face_points.append((sx, sy))

    # =====================================
    # MODE 1 - TRANSPARENT SCREEN
    # =====================================

    if mode == 0:

        panel = cv2.addWeighted(
            panel, 0.75,
            np.zeros_like(panel), 0.25,
            0
        )

        color = CYAN

        for connection in mp_face.FACEMESH_CONTOURS:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                color,
                1,
                cv2.LINE_AA
            )

    # =====================================
    # MODE 2 - CYAN NEON FACE MESH
    # =====================================

    elif mode == 1:

        gray = cv2.cvtColor(
            panel,
            cv2.COLOR_BGR2GRAY
        )

        panel = cv2.applyColorMap(
            gray,
            cv2.COLORMAP_OCEAN
        )

        panel = cv2.addWeighted(
            panel, 0.55,
            np.zeros_like(panel), 0.45,
            0
        )

        for connection in mp_face.FACEMESH_TESSELATION:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                CYAN,
                1,
                cv2.LINE_AA
            )

        for connection in mp_face.FACEMESH_CONTOURS:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

    # =====================================
    # MODE 3 - ORANGE / RED FACE EFFECT
    # =====================================

    else:

        smooth = cv2.bilateralFilter(
            panel,
            9,
            100,
            100
        )

        gray = cv2.cvtColor(
            smooth,
            cv2.COLOR_BGR2GRAY
        )

        panel = cv2.applyColorMap(
            gray,
            cv2.COLORMAP_INFERNO
        )

        panel = cv2.convertScaleAbs(
            panel,
            alpha=1.35,
            beta=10
        )

        for connection in mp_face.FACEMESH_CONTOURS:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                ORANGE,
                2,
                cv2.LINE_AA
            )

    return panel


# =========================================
# DISPLAY PANEL BETWEEN HANDS
# =========================================

def display_ar_screen(frame, panel, corners):

    source = np.array([
        [0, 0],
        [PANEL_W - 1, 0],
        [PANEL_W - 1, PANEL_H - 1],
        [0, PANEL_H - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        source,
        corners
    )

    warped = cv2.warpPerspective(
        panel,
        matrix,
        (WIDTH, HEIGHT)
    )

    mask = np.zeros(
        (PANEL_H, PANEL_W),
        dtype=np.uint8
    )

    mask[:] = 255

    warped_mask = cv2.warpPerspective(
        mask,
        matrix,
        (WIDTH, HEIGHT)
    )

    active = warped_mask > 0

    # Transparent AR blending
    frame[active] = cv2.addWeighted(
        frame[active],
        0.30,
        warped[active],
        0.70,
        0
    )

    # Neon screen border
    pts = corners.astype(np.int32)

    glow = frame.copy()

    cv2.polylines(
        glow,
        [pts],
        True,
        PURPLE,
        12,
        cv2.LINE_AA
    )

    frame[:] = cv2.addWeighted(
        glow,
        0.18,
        frame,
        0.82,
        0
    )

    cv2.polylines(
        frame,
        [pts],
        True,
        CYAN,
        3,
        cv2.LINE_AA
    )

    # Four corner highlights
    for point in pts:

        cv2.circle(
            frame,
            tuple(point),
            6,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )

    return frame


# =========================================
# MAIN APPLICATION
# =========================================

def run():

    global previous_corners

    camera = cv2.VideoCapture(0)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    if not camera.isOpened():

        print("Camera not found!")
        return

    print("AR FACE SCREEN STARTED")
    print("Show both hands and hold your fingers apart.")
    print("Press Q to exit.")

    start_time = time.time()

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        hand_results = hands.process(rgb)

        face_results = face_mesh.process(rgb)

        elapsed = time.time() - start_time

        # Automatically cycle through reference effects
        mode = int(elapsed / 5) % 3

        # Detect two-hand screen corners
        corners = get_screen_corners(
            hand_results,
            WIDTH,
            HEIGHT
        )

        if corners is not None:

            previous_corners = smooth_points(
                corners,
                previous_corners
            )

            # Build face effect
            panel = get_face_panel(
                frame,
                face_results,
                mode
            )

            if panel is not None:

                frame = display_ar_screen(
                    frame,
                    panel,
                    previous_corners
                )

        else:

            previous_corners = None

            cv2.putText(
                frame,
                "HOLD BOTH HANDS IN FRONT OF CAMERA",
                (220, 650),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                CYAN,
                2,
                cv2.LINE_AA
            )

        cv2.imshow(
            "AR FACE VIRTUAL SCREEN",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()

    hands.close()
    face_mesh.close()

    cv2.destroyAllWindows()

    print("AR SCREEN CLOSED")


# =========================================
# START
# =========================================

if __name__ == "__main__":
    run()