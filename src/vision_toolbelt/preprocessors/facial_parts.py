"""Facial parts cropping using MediaPipe."""

import cv2
import mediapipe as mp
import numpy as np


class FaceDetectionCrop:
    """Crops the main face from an image using MediaPipe Face Detection.

    Logic ported from rascunho/create_dataset.py.
    """

    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence
        )

    def __call__(self, image: np.ndarray) -> np.ndarray | None:
        """
        Args:
            image: Input image (H, W, C) in RGB or BGR.

        Returns:
            Cropped face image detailed by logic or None if no face found.
        """
        # Convert to RGB if needed (MediaPipe expects RGB)
        # We assume input might be BGR if read by cv2.imread without conversion
        # But to be safe, let's treat the input as if the user passes what they have.
        # Ideally preprocessors expect RGB or handle it.
        # The reference script converts BGR to RGB for processing.
        # Let's assume input is BGR for consistency with cv2, or handle RGB.
        # This toolbox assumes standard RGB/Gray inputs (see FaceDetectionCrop).
        # Let's stick to the script logic which does cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # We will assume input is BGR standard opencv.

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(image_rgb)

        if not results.detections:
            return None

        # Assume the first detection is the main face
        detection = results.detections[0]
        bboxC = detection.location_data.relative_bounding_box
        ih, iw, _ = image.shape

        # Calculate bounding box in pixels
        x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)

        # Calculate center
        cx = x + w // 2
        cy = y + h // 2

        # Non-square crop logic
        # Width: 1.1x face width (tight lateral)
        crop_width = int(w * 1.1)

        # Height: Top padding 0.3x, Bottom padding 0.3x
        pad_top = int(h * 0.3)
        pad_bottom = int(h * 0.3)

        y1 = max(0, y - pad_top)
        y2 = min(ih, y + h + pad_bottom)

        x1 = max(0, cx - crop_width // 2)
        x2 = min(iw, x1 + crop_width)

        # Adjust x1 if x2 hit the boundary to maintain width if possible, or just clip
        if x2 == iw:
            x1 = max(0, x2 - crop_width)
        
        # Ensure x1 is not less than 0
        x1 = max(0, x1)

        # Extract crop
        crop_img = image[y1:y2, x1:x2]

        if crop_img.size == 0:
            return None
            
        return crop_img


class EyesMeshCrop:
    """Crops the eyes region using MediaPipe Face Mesh.

    Logic ported from rascunho/create_eyes_dataset.py.
    """

    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence
        )
        
        # Eye indices (Left and Right eyes combined)
        # MediaPipe Face Mesh indices
        left_eye = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
        right_eye = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
        self.eyes_indices = left_eye + right_eye

    def __call__(self, image: np.ndarray) -> np.ndarray | None:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0] # Assume first face
        ih, iw, _ = image.shape

        # Get eye coordinates
        eye_points = []
        for idx in self.eyes_indices:
            lm = landmarks.landmark[idx]
            x, y = int(lm.x * iw), int(lm.y * ih)
            eye_points.append((x, y))

        if not eye_points:
            return None

        eye_points = np.array(eye_points)
        x, y, w, h = cv2.boundingRect(eye_points)

        # Calculate center
        cx = x + w // 2
        cy = y + h // 2

        # Rectangular crop logic to focus on eyes
        # Width: 1.2x (enough for corners)
        crop_width = int(w * 1.2)
        # Height: 3.0x eye height (to include eyebrows and under-eye context)
        crop_height = int(h * 3.0)

        x1 = cx - crop_width // 2
        y1 = cy - crop_height // 2
        x2 = x1 + crop_width
        y2 = y1 + crop_height

        # Pad if out of bounds (black canvas)
        # Using numpy slicing logic similar to the script
        crop_img = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)

        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(iw, x2)
        src_y2 = min(ih, y2)

        dst_x1 = src_x1 - x1
        dst_y1 = src_y1 - y1
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)

        if src_x2 > src_x1 and src_y2 > src_y1:
            crop_img[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]
            return crop_img
        
        return None


class MouthMeshCrop:
    """Crops the mouth region using MediaPipe Face Mesh.

    Logic ported from rascunho/create_mouth_dataset.py.
    """

    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence
        )
        
        # Mouth indices (Outer lips)
        self.mouth_indices = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, # Lower outer
            185, 40, 39, 37, 0, 267, 269, 270, 409, 291  # Upper outer
        ]

    def __call__(self, image: np.ndarray) -> np.ndarray | None:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0] # Assume first face
        ih, iw, _ = image.shape

        # Get mouth coordinates
        mouth_points = []
        for idx in self.mouth_indices:
            lm = landmarks.landmark[idx]
            x, y = int(lm.x * iw), int(lm.y * ih)
            mouth_points.append((x, y))

        if not mouth_points:
            return None

        mouth_points = np.array(mouth_points)
        x, y, w, h = cv2.boundingRect(mouth_points)

        # Calculate center
        cx = x + w // 2
        cy = y + h // 2

        # Rectangular crop logic to focus on mouth
        # Width: 1.5x (increased lateral margin)
        crop_width = int(w * 1.5)
        # Height: 2.5x mouth height (tight vertical crop compared to square)
        crop_height = int(h * 2.5)

        x1 = cx - crop_width // 2
        y1 = cy - crop_height // 2
        x2 = x1 + crop_width
        y2 = y1 + crop_height

        # Pad if out of bounds (black canvas)
        crop_img = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)

        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(iw, x2)
        src_y2 = min(ih, y2)

        dst_x1 = src_x1 - x1
        dst_y1 = src_y1 - y1
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)

        if src_x2 > src_x1 and src_y2 > src_y1:
            crop_img[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]
            return crop_img

        return None
