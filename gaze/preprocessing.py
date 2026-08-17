import cv2
import numpy as np
import torch

from . import config


def _to_tensor(img_bgr, out_w, out_h):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if (img.shape[1], img.shape[0]) != (out_w, out_h):
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = (img - config.PIXEL_MEAN) / config.PIXEL_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def preprocess_eye(img_bgr):
    return _to_tensor(img_bgr, config.EYE_IN_W, config.EYE_IN_H)


def preprocess_face(img_bgr):
    return _to_tensor(img_bgr, config.FACE_IN_W, config.FACE_IN_H)


def normalize_pose(pose_deg, pose_mean, pose_std):
    pose = np.asarray(pose_deg, dtype=np.float32)
    return torch.from_numpy((pose - pose_mean) / pose_std).float()


def build_model_inputs(extraction_result, pose_mean, pose_std, device):
    left = preprocess_eye(extraction_result.left_eye).unsqueeze(0).to(device)
    right = preprocess_eye(extraction_result.right_eye).unsqueeze(0).to(device)
    face = preprocess_face(extraction_result.face).unsqueeze(0).to(device)
    pose = normalize_pose(extraction_result.pose, pose_mean, pose_std).unsqueeze(0).to(device)
    return left, right, face, pose
