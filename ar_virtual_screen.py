import cv2
import mediapipe as mp
import numpy as np
import time
import math

# =====================================================
# AR VIRTUAL SCREEN - HAND GESTURE CONTROL
# =====================================================

WIDTH = 960
HEIGHT = 540

CAMERA_INDEX = 0

SMOOTHING = 0.35
MIN_SCREEN_AREA = 3500
MIN_CORNER_DISTANCE = 25

PANEL_W = 800
PANEL_H = 450

# OpenCV uses BGR colours
CYAN = (255, 245, 0)
PURPLE = (220, 40, 255)
ORANGE = (0, 130, 255)
WHITE = (255, 255, 255)
DARK = (15, 12, 25)

# =====================================================
# MEDIAPIPE INITIALIZATION
# =====================================================

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.55,
    min_tracking_confidence=0.55
)

face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

previous_corners = None


# =====================================================
# SMOOTH MOVEMENT
# =====================================================

def smooth_points(current, previous):

    if previous is None:
        return current.copy()

    return (
        previous * (1 - SMOOTHING)
        + current * SMOOTHING
    ).astype(np.float32)


# =====================================================
# DISTANCE BETWEEN POINTS
# =====================================================

def distance(p1, p2):

    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


# =====================================================
# DETECT FOUR SCREEN CORNERS
# =====================================================

def get_screen_corners(results, width, height):

    if not results.multi_hand_landmarks:
        return None

    if len(results.multi_hand_landmarks) < 2:
        return None

    detected_hands = []

    for hand in results.multi_hand_landmarks:

        thumb = hand.landmark[4]
        index = hand.landmark[8]
        wrist = hand.landmark[0]

        thumb_point = np.array([
            thumb.x * width,
            thumb.y * height
        ], dtype=np.float32)

        index_point = np.array([
            index.x * width,
            index.y * height
        ], dtype=np.float32)

        detected_hands.append({
            "wrist_x": wrist.x * width,
            "points": [thumb_point, index_point]
        })

    # Arrange hands from left to right
    detected_hands.sort(
        key=lambda item: item["wrist_x"]
    )

    left_hand = detected_hands[0]["points"]
    right_hand = detected_hands[1]["points"]

    # Arrange fingertips from top to bottom
    left_hand.sort(key=lambda p: p[1])
    right_hand.sort(key=lambda p: p[1])

    # Four virtual screen corners
    corners = np.array([
        left_hand[0],
        right_hand[0],
        right_hand[1],
        left_hand[1]
    ], dtype=np.float32)

    area = abs(cv2.contourArea(corners))

    if area < MIN_SCREEN_AREA:
        return None

    # Check that the corners are not too close
    for i in range(4):

        next_i = (i + 1) % 4

        if distance(
            corners[i],
            corners[next_i]
        ) < MIN_CORNER_DISTANCE:
            return None

    # Reject invalid or crossed quadrilaterals
    if not cv2.isContourConvex(
        corners.astype(np.int32)
    ):
        return None

    return corners


# =====================================================
# DRAW FUTURISTIC GRID
# =====================================================

def draw_grid(panel):

    h, w = panel.shape[:2]

    for x in range(0, w, 40):

        cv2.line(
            panel,
            (x, 0),
            (x, h),
            (100, 90, 40),
            1,
            cv2.LINE_AA
        )

    for y in range(0, h, 40):

        cv2.line(
            panel,
            (0, y),
            (w, y),
            (100, 90, 40),
            1,
            cv2.LINE_AA
        )

    return panel


# =====================================================
# FACE VIRTUAL DISPLAY
# =====================================================

def create_face_panel(frame, face_results, mode):

    if not face_results.multi_face_landmarks:
        return None

    face = face_results.multi_face_landmarks[0]

    h, w = frame.shape[:2]

    points = np.array([
        [lm.x * w, lm.y * h]
        for lm in face.landmark
    ], dtype=np.float32)

    x1 = max(0, int(points[:, 0].min() - 55))
    y1 = max(0, int(points[:, 1].min() - 65))

    x2 = min(w, int(points[:, 0].max() + 55))
    y2 = min(h, int(points[:, 1].max() + 65))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    panel = cv2.resize(
        crop,
        (PANEL_W, PANEL_H)
    )

    face_points = []

    for px, py in points:

        sx = int(
            (px - x1) * PANEL_W / (x2 - x1)
        )

        sy = int(
            (py - y1) * PANEL_H / (y2 - y1)
        )

        face_points.append((sx, sy))

    # MODE 0 - TRANSPARENT CYAN GLASS

    if mode == 0:

        panel = cv2.addWeighted(
            panel,
            0.65,
            np.zeros_like(panel),
            0.35,
            0
        )

        draw_grid(panel)

        for connection in mp_face.FACEMESH_CONTOURS:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                CYAN,
                1,
                cv2.LINE_AA
            )

    # MODE 1 - PURPLE FACE MESH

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
            panel,
            0.65,
            np.zeros_like(panel),
            0.35,
            0
        )

        for connection in mp_face.FACEMESH_TESSELATION:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                PURPLE,
                1,
                cv2.LINE_AA
            )

        for connection in mp_face.FACEMESH_CONTOURS:

            a, b = connection

            cv2.line(
                panel,
                face_points[a],
                face_points[b],
                WHITE,
                2,
                cv2.LINE_AA
            )

    # MODE 2 - ORANGE HOLOGRAM

    elif mode == 2:

        gray = cv2.cvtColor(
            panel,
            cv2.COLOR_BGR2GRAY
        )

        panel = cv2.applyColorMap(
            gray,
            cv2.COLORMAP_INFERNO
        )

        panel = cv2.convertScaleAbs(
            panel,
            alpha=1.25,
            beta=5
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


# =====================================================
# FALLBACK VIRTUAL HUD
# =====================================================

def create_hud_panel(mode):

    panel = np.zeros(
        (PANEL_H, PANEL_W, 3),
        dtype=np.uint8
    )

    panel[:] = (20, 12, 35)

    draw_grid(panel)

    if mode == 0:
        color = CYAN
    elif mode == 1:
        color = PURPLE
    else:
        color = ORANGE

    cv2.rectangle(
        panel,
        (12, 12),
        (PANEL_W - 12, PANEL_H - 12),
        color,
        2
    )

    cv2.putText(
        panel,
        "AR VIRTUAL SCREEN",
        (45, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        WHITE,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        panel,
        "GESTURE INTERFACE ACTIVE",
        (45, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA
    )

    # Animated waveform
    t = time.time()

    previous = None

    for x in range(30, PANEL_W - 30, 4):

        y = int(
            PANEL_H / 2
            + math.sin(x * 0.025 + t * 3) * 45
        )

        if previous is not None:

            cv2.line(
                panel,
                previous,
                (x, y),
                color,
                2,
                cv2.LINE_AA
            )

        previous = (x, y)

    cv2.putText(
        panel,
        "TWO HAND TRACKING",
        (45, PANEL_H - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        WHITE,
        1,
        cv2.LINE_AA
    )

    return panel


# =====================================================
# DISPLAY SCREEN BETWEEN HANDS
# =====================================================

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

    # Transparent screen blending
    active = warped_mask > 0

    frame[active] = cv2.addWeighted(
        frame[active],
        0.35,
        warped[active],
        0.65,
        0
    )

    pts = corners.astype(np.int32)

    # Neon glow
    glow = frame.copy()

    cv2.polylines(
        glow,
        [pts],
        True,
        PURPLE,
        15,
        cv2.LINE_AA
    )

    frame[:] = cv2.addWeighted(
        glow,
        0.22,
        frame,
        0.78,
        0
    )

    # Main cyan border
    cv2.polylines(
        frame,
        [pts],
        True,
        CYAN,
        3,
        cv2.LINE_AA
    )

    # White corner highlights
    for point in pts:

        cv2.circle(
            frame,
            tuple(point),
            7,
            WHITE,
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            tuple(point),
            13,
            CYAN,
            2,
            cv2.LINE_AA
        )

    return frame


# =====================================================
# MAIN APPLICATION
# =====================================================

def run():

    global previous_corners

    camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    if not camera.isOpened():

        print("ERROR: Camera not found!")
        print("Check Windows camera permissions.")
        return

    print("--------------------------------")
    print("AR VIRTUAL SCREEN STARTED")
    print("--------------------------------")
    print("Show both hands in front of camera.")
    print("Press M to change visual mode.")
    print("Press Q to exit.")

    mode = 0
    last_mode_change = time.time()

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame could not be read.")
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

        # Get four hand corners
        corners = get_screen_corners(
            hand_results,
            WIDTH,
            HEIGHT
        )

        # Build visual panel
        panel = create_face_panel(
            frame,
            face_results,
            mode
        )

        if panel is None:
            panel = create_hud_panel(mode)

        # Display between hands
        if corners is not None:

            previous_corners = smooth_points(
                corners,
                previous_corners
            )

            frame = display_ar_screen(
                frame,
                panel,
                previous_corners
            )

            status = "VIRTUAL SCREEN ACTIVE"

        else:

            previous_corners = None

            hand_count = (
                len(hand_results.multi_hand_landmarks)
                if hand_results.multi_hand_landmarks
                else 0
            )

            if hand_count == 0:
                status = "SHOW BOTH HANDS"
            elif hand_count == 1:
                status = "SHOW YOUR SECOND HAND"
            else:
                status = "MOVE FINGERTIPS FARTHER APART"

        # Status information
        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            CYAN,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "M: CHANGE MODE     Q: EXIT",
            (20, HEIGHT - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            WHITE,
            1,
            cv2.LINE_AA
        )

        cv2.imshow(
            "AR VIRTUAL SCREEN - HAND GESTURES",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("m"):

            mode = (mode + 1) % 3

            print("Visual mode:", mode)

    camera.release()

    hands.close()
    face_mesh.close()

    cv2.destroyAllWindows()

    print("AR VIRTUAL SCREEN CLOSED")


# =====================================================
# START APPLICATION
# =====================================================

if __name__ == "__main__":
    run()