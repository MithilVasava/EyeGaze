# capture resolution
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720

#mediapipe landmarker model
DEFAULT_LANDMARKER_PATH = "models/face_landmarker.task"


EYE_PADDING_PX = 20    # padding around the eye landmark contour
FACE_PADDING_PX = 30   # same for face

EYE_SAVE_W, EYE_SAVE_H = 160, 100
FACE_SAVE_W, FACE_SAVE_H = 224, 224

EYE_IN_W, EYE_IN_H = 160, 100
FACE_IN_W, FACE_IN_H = 112, 112

# Normalization
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5

# mediapipe landmarks points
LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 157, 173, 144, 145, 153, 154, 155]
RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380, 381, 382]


GRID_SIZE = 7
GRID_MARGIN = 0.06 # keep dots off the extreme screen edge
FRAMES_PER_TARGET = 40
WARMUP_FRAMES = 15



CSV_FIELDS = [
    "sample_id",
    "left_eye",
    "right_eye",
    "face",
    "target_x",
    "target_y",
    "yaw",
    "pitch",
    "roll",
    "screen_w",
    "screen_h",
    "session_id",
    "block_id",
    "timestamp",
]
