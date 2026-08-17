import os
import sys
import subprocess

import cv2
import numpy as np
import mediapipe as mp

from . import config

BACKENDS = ("tasks", "mesh")

def _landmark_to_pixel(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    return max(0, min(width - 1, x)), max(0, min(height - 1, y))


def _crop_from_points(image, points, padding, out_w, out_h):
    h, w = image.shape[:2]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(w - 1, max(xs) + padding)
    y2 = min(h - 1, max(ys) + padding)

    if x2 <= x1 or y2 <= y1:
        return None, None

    crop = image[y1:y2 + 1, x1:x2 + 1]
    if crop.size == 0:
        return None, None

    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA), (x1, y1, x2, y2)


def _rotation_matrix_to_euler(R): # convert the rotation matrix to euler
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy < 1e-6:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0.0
    else:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    return float(np.degrees(y)), float(np.degrees(x)), float(np.degrees(z))


_PNP_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),           # nose tip
    (0.0, -330.0, -65.0),      # chin
    (-225.0, 170.0, -135.0),   # left eye outer corner
    (225.0, 170.0, -135.0),    # right eye outer corner
    (-150.0, -150.0, -125.0),  # left mouth corner
    (150.0, -150.0, -125.0),   # right mouth corner
], dtype=np.float64)

_PNP_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]


def _solvepnp_head_pose(landmarks_px, img_w, img_h):
    image_points = np.array([landmarks_px[i] for i in _PNP_LANDMARK_IDX], dtype=np.float64)
    focal = float(img_w)
    cam = np.array([[focal, 0, img_w / 2.0],
                    [0, focal, img_h / 2.0],
                    [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(_PNP_MODEL_3D, image_points, cam,
                               np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return _rotation_matrix_to_euler(R)


class ExtractionResult:
    __slots__ = ("left_eye", "right_eye", "face", "yaw", "pitch", "roll",
                 "left_bbox", "right_bbox", "face_bbox")

    def __init__(self, left_eye, right_eye, face, yaw, pitch, roll,
                 left_bbox, right_bbox, face_bbox):
        self.left_eye = left_eye
        self.right_eye = right_eye
        self.face = face
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.left_bbox = left_bbox
        self.right_bbox = right_bbox
        self.face_bbox = face_bbox

    @property
    def pose(self):
        return np.array([self.yaw, self.pitch, self.roll], dtype=np.float32)


class _TasksBackend:
    name = "tasks"

    def __init__(self, model_path, delegate="cpu"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Landmarker model not found at {model_path}\n"
                f"  mkdir -p models && curl -L -o models/face_landmarker.task \\\n"
                f"    https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                f"face_landmarker/float16/1/face_landmarker.task")

        BaseOptions = mp.tasks.BaseOptions
        d = (BaseOptions.Delegate.GPU if delegate.lower() == "gpu"
             else BaseOptions.Delegate.CPU)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path, delegate=d),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        pts = [_landmark_to_pixel(lm, w, h) for lm in res.face_landmarks[0]]

        mats = res.facial_transformation_matrixes
        if not mats:
            return None
        pose = _rotation_matrix_to_euler(np.array(mats[0]).reshape(4, 4)[:3, :3])
        return pts, pose

    def close(self):
        self.landmarker.close()


class _MeshBackend:
    name = "mesh"

    def __init__(self, model_path=None, delegate="cpu"):
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            raise RuntimeError(
                "mp.solutions.face_mesh is unavailable in this MediaPipe build.\n"
                "Install a version that still ships the legacy solutions API:\n"
                "    pip install \"mediapipe==0.10.21\"")
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        pts = [_landmark_to_pixel(lm, w, h) for lm in res.multi_face_landmarks[0].landmark]

        pose = _solvepnp_head_pose(pts, w, h)
        if pose is None:
            return None
        return pts, pose

    def close(self):
        self.mesh.close()


class FaceExtractor:
    def __init__(self, model_path=None, backend="auto", delegate="cpu", verbose=True):
        model_path = model_path or config.DEFAULT_LANDMARKER_PATH

        if backend == "auto":
            backend = "tasks" if backend_works("tasks", model_path, delegate) else "mesh"
            if verbose:
                print(f"[extraction] auto-selected backend: {backend}")

        if backend == "tasks":
            self.impl = _TasksBackend(model_path, delegate)
        elif backend == "mesh":
            self.impl = _MeshBackend(model_path, delegate)
        else:
            raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS} or 'auto'")

        self.backend = self.impl.name

    def extract(self, frame_bgr):

        got = self.impl.detect(frame_bgr)
        if got is None:
            return None
        pts, (yaw, pitch, roll) = got

        left_pts = [pts[i] for i in config.LEFT_EYE_INDICES]
        right_pts = [pts[i] for i in config.RIGHT_EYE_INDICES]

        left_eye, left_bbox = _crop_from_points(
            frame_bgr, left_pts, config.EYE_PADDING_PX, config.EYE_SAVE_W, config.EYE_SAVE_H)
        right_eye, right_bbox = _crop_from_points(
            frame_bgr, right_pts, config.EYE_PADDING_PX, config.EYE_SAVE_W, config.EYE_SAVE_H)
        face, face_bbox = _crop_from_points(
            frame_bgr, pts, config.FACE_PADDING_PX, config.FACE_SAVE_W, config.FACE_SAVE_H)

        if left_eye is None or right_eye is None or face is None:
            return None

        return ExtractionResult(left_eye, right_eye, face, yaw, pitch, roll,
                                left_bbox, right_bbox, face_bbox)

    def close(self):
        self.impl.close()


_PROBE = """
import sys, numpy as np
sys.path.insert(0, {root!r})
from gaze.extraction import FaceExtractor
ex = FaceExtractor({model!r}, backend={backend!r}, delegate={delegate!r}, verbose=False)
ex.extract(np.zeros((240, 320, 3), np.uint8))
ex.close()
print("PROBE_OK")
"""


def backend_works(backend, model_path=None, delegate="cpu", timeout=90):

    model_path = model_path or config.DEFAULT_LANDMARKER_PATH
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = _PROBE.format(root=root, model=model_path, backend=backend, delegate=delegate)
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=timeout)
        return "PROBE_OK" in out.stdout
    except (subprocess.TimeoutExpired, OSError):
        return False


def open_camera(camera_id=0):
    # open webcam for given resolution
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_id}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_HEIGHT)

    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (aw, ah) != (config.CAPTURE_WIDTH, config.CAPTURE_HEIGHT):
        print(f"WARNING: camera gave {aw}x{ah}, expected "
              f"{config.CAPTURE_WIDTH}x{config.CAPTURE_HEIGHT}. Crop padding is in fixed "
              f"pixels, so train/inference crops will not match unless this is consistent.")
    return cap