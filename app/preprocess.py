import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class FaceQualityResult:
    is_valid: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    FACE_NOT_FOUND = ("FACE_NOT_FOUND", "未检测到人脸，请上传包含清晰人脸的图片")
    FACE_TOO_SMALL = ("FACE_TOO_SMALL", "检测到的人脸过小，请上传人脸更大的图片")
    FACE_NEAR_BOUNDARY = ("FACE_NEAR_BOUNDARY", "人脸靠近图片边缘，关键点不完整，请确保人脸在图片中央")
    EYES_OCCLUDED = ("EYES_OCCLUDED", "眼睛区域可能被遮挡（如戴眼镜），请上传无遮挡的人脸图片")
    FACE_OCCLUDED = ("FACE_OCCLUDED", "人脸可能被遮挡，关键点不完整，请上传无遮挡的清晰人脸图片")
    FACE_TILT_EXCESSIVE = ("FACE_TILT_EXCESSIVE", "人脸倾斜角度过大，请上传正面人脸图片")

    @classmethod
    def fail(cls, error_tuple: Tuple[str, str]) -> "FaceQualityResult":
        return cls(is_valid=False, error_code=error_tuple[0], error_message=error_tuple[1])

    @classmethod
    def ok(cls) -> "FaceQualityResult":
        return cls(is_valid=True)


class FacePreprocessor:
    LEFT_EYE_UPPER = [159, 160, 161, 158]
    LEFT_EYE_LOWER = [145, 144, 163, 7]
    RIGHT_EYE_UPPER = [386, 385, 384, 387]
    RIGHT_EYE_LOWER = [374, 373, 380, 382]
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362
    NOSE_TIP = 1
    MOUTH_LEFT = 61
    MOUTH_RIGHT = 291
    FOREHEAD_TOP = 10
    CHIN_BOTTOM = 152
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454

    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size
        self.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

    def detect_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return None
        
        landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]
        landmark_array = np.zeros((478, 2), dtype=np.float32)
        
        for i, landmark in enumerate(landmarks.landmark):
            landmark_array[i] = [landmark.x * w, landmark.y * h]
        
        return landmark_array

    def _compute_ear(self, landmarks: np.ndarray, upper_ids: list, lower_ids: list) -> float:
        upper_pts = landmarks[upper_ids]
        lower_pts = landmarks[lower_ids]
        p1 = upper_pts[0]
        p2 = upper_pts[-1]
        upper_dist = np.linalg.norm(p1 - p2)
        lower_dist = np.linalg.norm(lower_pts[0] - lower_pts[-1])
        horizontal = np.linalg.norm(landmarks[self.LEFT_EYE_OUTER] - landmarks[self.LEFT_EYE_INNER])
        if horizontal < 1e-6:
            return 0.0
        return (upper_dist + lower_dist) / (2.0 * horizontal)

    def validate_face_quality(self, landmarks: np.ndarray, image: np.ndarray) -> FaceQualityResult:
        h, w = image.shape[:2]

        face_xs = landmarks[:, 0]
        face_ys = landmarks[:, 1]
        face_w = face_xs.max() - face_xs.min()
        face_h = face_ys.max() - face_ys.min()

        face_ratio = (face_w * face_h) / (w * h)
        if face_ratio < 0.05:
            return FaceQualityResult.fail(FaceQualityResult.FACE_TOO_SMALL)

        margin_x = face_w * 0.05
        margin_y = face_h * 0.05
        key_ids = [
            self.LEFT_EYE_OUTER, self.RIGHT_EYE_OUTER,
            self.NOSE_TIP, self.MOUTH_LEFT, self.MOUTH_RIGHT,
            self.FOREHEAD_TOP, self.CHIN_BOTTOM,
            self.LEFT_CHEEK, self.RIGHT_CHEEK
        ]
        for kid in key_ids:
            pt = landmarks[kid]
            if pt[0] < margin_x or pt[0] > w - margin_x or pt[1] < margin_y or pt[1] > h - margin_y:
                return FaceQualityResult.fail(FaceQualityResult.FACE_NEAR_BOUNDARY)

        left_ear = self._compute_ear(landmarks, self.LEFT_EYE_UPPER, self.LEFT_EYE_LOWER)
        right_ear = self._compute_ear(landmarks, self.RIGHT_EYE_UPPER, self.RIGHT_EYE_LOWER)
        avg_ear = (left_ear + right_ear) / 2.0
        if avg_ear < 0.12:
            return FaceQualityResult.fail(FaceQualityResult.EYES_OCCLUDED)

        left_eye_center = landmarks[self.LEFT_EYE_OUTER] * 0.5 + landmarks[self.LEFT_EYE_INNER] * 0.5
        right_eye_center = landmarks[self.RIGHT_EYE_OUTER] * 0.5 + landmarks[self.RIGHT_EYE_INNER] * 0.5
        eye_tilt = abs(left_eye_center[1] - right_eye_center[1])
        eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
        if eye_distance < 1e-6:
            return FaceQualityResult.fail(FaceQualityResult.FACE_OCCLUDED)
        tilt_angle = np.degrees(np.arctan2(eye_tilt, eye_distance))
        if tilt_angle > 20:
            return FaceQualityResult.fail(FaceQualityResult.FACE_TILT_EXCESSIVE)

        nose = landmarks[self.NOSE_TIP]
        eye_mid_x = (left_eye_center[0] + right_eye_center[0]) / 2.0
        nose_offset = abs(nose[0] - eye_mid_x) / eye_distance
        if nose_offset > 0.4:
            return FaceQualityResult.fail(FaceQualityResult.FACE_OCCLUDED)

        mouth_left = landmarks[self.MOUTH_LEFT]
        mouth_right = landmarks[self.MOUTH_RIGHT]
        mouth_width = np.linalg.norm(mouth_left - mouth_right)
        mouth_eye_ratio = mouth_width / eye_distance if eye_distance > 1e-6 else 999
        if mouth_eye_ratio < 0.2 or mouth_eye_ratio > 2.5:
            return FaceQualityResult.fail(FaceQualityResult.FACE_OCCLUDED)

        return FaceQualityResult.ok()

    def get_alignment_points(self, landmarks: np.ndarray) -> np.ndarray:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose_tip = landmarks[1]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        return np.array([
            left_eye,
            right_eye,
            nose_tip,
            left_mouth,
            right_mouth
        ], dtype=np.float32)

    def get_reference_points(self) -> np.ndarray:
        w, h = self.target_size
        return np.array([
            [0.35 * w, 0.45 * h],
            [0.65 * w, 0.45 * h],
            [0.50 * w, 0.60 * h],
            [0.38 * w, 0.78 * h],
            [0.62 * w, 0.78 * h]
        ], dtype=np.float32)

    def align_face(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        src_pts = self.get_alignment_points(landmarks)
        dst_pts = self.get_reference_points()
        
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        aligned = cv2.warpAffine(
            image, M, self.target_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        
        return aligned

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)

    def normalize(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return image

    def to_tensor(self, image: np.ndarray) -> np.ndarray:
        tensor = np.transpose(image, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor.astype(np.float32)

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], FaceQualityResult]:
        landmarks = self.detect_landmarks(image)
        
        if landmarks is None:
            quality = FaceQualityResult.fail(FaceQualityResult.FACE_NOT_FOUND)
            aligned = self.resize_image(image)
            normalized = self.normalize(aligned)
            tensor = self.to_tensor(normalized)
            return tensor, aligned, None, quality
        
        quality = self.validate_face_quality(landmarks, image)
        
        if not quality.is_valid:
            aligned = self.resize_image(image)
            normalized = self.normalize(aligned)
            tensor = self.to_tensor(normalized)
            return tensor, aligned, None, quality
        
        aligned = self.align_face(image, landmarks)
        normalized = self.normalize(aligned)
        tensor = self.to_tensor(normalized)
        
        return tensor, aligned, landmarks, quality

    def denormalize(self, tensor: np.ndarray) -> np.ndarray:
        image = tensor.squeeze().transpose(1, 2, 0)
        image = image * self.std + self.mean
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)
        return image

    def postprocess(self, output_tensor: np.ndarray, original_image: np.ndarray, 
                    landmarks: Optional[np.ndarray] = None) -> np.ndarray:
        result = self.denormalize(output_tensor)
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        
        if landmarks is not None:
            h, w = original_image.shape[:2]
            src_pts = self.get_alignment_points(landmarks)
            dst_pts = self.get_reference_points()
            
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
            M_inv = cv2.invertAffineTransform(M)
            
            result_full = cv2.warpAffine(
                result, M_inv, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT
            )
            
            mask = np.zeros_like(original_image, dtype=np.float32)
            face_pts = landmarks.astype(np.int32)
            hull = cv2.convexHull(face_pts)
            cv2.fillConvexPoly(mask, hull, (1.0, 1.0, 1.0))
            
            center = tuple(np.mean(face_pts, axis=0).astype(np.int32))
            mask = cv2.GaussianBlur(mask, (51, 51), 30)
            
            result = (mask * result_full + (1 - mask) * original_image).astype(np.uint8)
        else:
            result = cv2.resize(result, (original_image.shape[1], original_image.shape[0]))
        
        return result

    def close(self):
        self.face_mesh.close()
