"""Postprocessors for keypoint detection / pose estimation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapDecoder(nn.Module):
    """Decode keypoint coordinates from heatmaps.

    Extracts keypoint locations from heatmaps using either
    argmax or soft-argmax approaches.

    Args:
        method: Decoding method ('argmax', 'soft_argmax', 'dark')
        kernel_size: Kernel size for sub-pixel refinement (DARK method)
    """

    def __init__(
        self,
        method: str = "soft_argmax",
        kernel_size: int = 3,
    ):
        super().__init__()
        self.method = method
        self.kernel_size = kernel_size

    def forward(
        self,
        heatmaps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode keypoints from heatmaps.

        Args:
            heatmaps: Heatmaps (B, K, H, W) where K is number of keypoints

        Returns:
            keypoints: Coordinates (B, K, 2) in [x, y] format
            scores: Confidence scores (B, K)
        """
        B, K, H, W = heatmaps.shape
        device = heatmaps.device

        if self.method == "argmax":
            return self._decode_argmax(heatmaps)
        elif self.method == "soft_argmax":
            return self._decode_soft_argmax(heatmaps)
        elif self.method == "dark":
            return self._decode_dark(heatmaps)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _decode_argmax(
        self, heatmaps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Simple argmax decoding."""
        B, K, H, W = heatmaps.shape

        # Flatten spatial dims
        heatmaps_flat = heatmaps.view(B, K, -1)

        # Get max indices and scores
        scores, indices = heatmaps_flat.max(dim=-1)

        # Convert to x, y coordinates
        y = indices // W
        x = indices % W

        keypoints = torch.stack([x.float(), y.float()], dim=-1)

        return keypoints, scores

    def _decode_soft_argmax(
        self, heatmaps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Soft-argmax (differentiable) decoding."""
        B, K, H, W = heatmaps.shape
        device = heatmaps.device

        # Create coordinate grids
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        y_coords = torch.arange(H, device=device, dtype=torch.float32)

        # Softmax over spatial dimensions
        heatmaps_flat = heatmaps.view(B, K, -1)
        weights = F.softmax(heatmaps_flat, dim=-1).view(B, K, H, W)

        # Weighted sum of coordinates
        x = (weights.sum(dim=2) * x_coords).sum(dim=-1)  # (B, K)
        y = (weights.sum(dim=3) * y_coords).sum(dim=-1)  # (B, K)

        keypoints = torch.stack([x, y], dim=-1)

        # Max activation as score
        scores = heatmaps_flat.max(dim=-1).values

        return keypoints, scores

    def _decode_dark(
        self, heatmaps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DARK (Distribution-Aware coordinate Representation of Keypoints).

        Uses Taylor expansion for sub-pixel accuracy.

        Paper: "Distribution-Aware Coordinate Representation for Human Pose Estimation"
        """
        B, K, H, W = heatmaps.shape

        # First get argmax
        keypoints, scores = self._decode_argmax(heatmaps)

        # Apply Gaussian modulation for sub-pixel refinement
        # Get neighborhood around each keypoint
        for b in range(B):
            for k in range(K):
                x, y = int(keypoints[b, k, 0]), int(keypoints[b, k, 1])

                # Check bounds
                if x <= 0 or x >= W - 1 or y <= 0 or y >= H - 1:
                    continue

                # Get local patch
                hm = heatmaps[b, k]

                # Compute gradient via finite differences
                dx = (hm[y, x + 1] - hm[y, x - 1]) / 2
                dy = (hm[y + 1, x] - hm[y - 1, x]) / 2

                # Compute Hessian
                dxx = hm[y, x + 1] + hm[y, x - 1] - 2 * hm[y, x]
                dyy = hm[y + 1, x] + hm[y - 1, x] - 2 * hm[y, x]
                dxy = (hm[y + 1, x + 1] + hm[y - 1, x - 1] - 
                       hm[y + 1, x - 1] - hm[y - 1, x + 1]) / 4

                # Solve for offset
                det = dxx * dyy - dxy * dxy
                if abs(det) > 1e-6:
                    offset_x = -(dyy * dx - dxy * dy) / det
                    offset_y = -(dxx * dy - dxy * dx) / det

                    # Clamp offset
                    offset_x = max(-0.5, min(0.5, offset_x.item()))
                    offset_y = max(-0.5, min(0.5, offset_y.item()))

                    keypoints[b, k, 0] += offset_x
                    keypoints[b, k, 1] += offset_y

        return keypoints, scores


class IntegralDecoder(nn.Module):
    """Integral regression decoder.

    Uses soft-argmax with learnable temperature.

    Args:
        temperature: Initial softmax temperature
        learnable: Whether temperature is learnable
    """

    def __init__(
        self,
        temperature: float = 1.0,
        learnable: bool = False,
    ):
        super().__init__()
        if learnable:
            self.temperature = nn.Parameter(torch.tensor(temperature))
        else:
            self.temperature = temperature

    def forward(
        self,
        heatmaps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode keypoints using integral regression."""
        B, K, H, W = heatmaps.shape
        device = heatmaps.device

        # Create normalized coordinate grids [0, 1]
        x_coords = torch.linspace(0, 1, W, device=device)
        y_coords = torch.linspace(0, 1, H, device=device)

        # Apply temperature scaling and softmax
        heatmaps_scaled = heatmaps / self.temperature
        heatmaps_flat = heatmaps_scaled.view(B, K, -1)
        weights = F.softmax(heatmaps_flat, dim=-1).view(B, K, H, W)

        # Compute expected coordinates
        x = (weights.sum(dim=2) * x_coords).sum(dim=-1)
        y = (weights.sum(dim=3) * y_coords).sum(dim=-1)

        keypoints = torch.stack([x, y], dim=-1)
        scores = heatmaps.view(B, K, -1).max(dim=-1).values

        return keypoints, scores


class AssociativeEmbeddingDecoder(nn.Module):
    """Decode multi-person keypoints using associative embeddings.

    Groups keypoints belonging to the same person based on tag embeddings.

    Paper: "Associative Embedding: End-to-End Learning for Joint Detection and Grouping"

    Args:
        num_keypoints: Number of keypoint types
        detection_threshold: Threshold for keypoint detection
        tag_threshold: Maximum tag distance for grouping
        max_persons: Maximum number of persons to detect
    """

    def __init__(
        self,
        num_keypoints: int = 17,
        detection_threshold: float = 0.1,
        tag_threshold: float = 1.0,
        max_persons: int = 30,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.detection_threshold = detection_threshold
        self.tag_threshold = tag_threshold
        self.max_persons = max_persons

    def forward(
        self,
        heatmaps: torch.Tensor,
        tags: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Decode multi-person keypoints.

        Args:
            heatmaps: Keypoint heatmaps (B, K, H, W)
            tags: Tag embeddings (B, K, D, H, W) where D is embedding dim

        Returns:
            List of dicts per image with 'keypoints' (N, K, 3) and 'scores' (N,)
        """
        B, K, H, W = heatmaps.shape

        results = []
        for b in range(B):
            # Detect all keypoints
            detections = self._detect_keypoints(heatmaps[b], tags[b])

            # Group by tag similarity
            persons = self._group_keypoints(detections)

            results.append(persons)

        return results

    def _detect_keypoints(
        self,
        heatmaps: torch.Tensor,
        tags: torch.Tensor,
    ) -> list[list[dict]]:
        """Detect keypoints for each type."""
        K, H, W = heatmaps.shape
        D = tags.shape[1]

        detections = []
        for k in range(K):
            hm = heatmaps[k]
            tag = tags[k]

            # Find local maxima above threshold
            mask = hm > self.detection_threshold

            # Simple NMS via max pooling
            pool = F.max_pool2d(hm.unsqueeze(0).unsqueeze(0), 3, 1, 1).squeeze()
            mask = mask & (hm == pool)

            # Get coordinates
            ys, xs = torch.where(mask)

            kp_list = []
            for y, x in zip(ys.tolist(), xs.tolist()):
                kp_list.append({
                    "x": x,
                    "y": y,
                    "score": hm[y, x].item(),
                    "tag": tag[:, y, x].cpu().numpy(),
                })

            detections.append(kp_list)

        return detections

    def _group_keypoints(
        self,
        detections: list[list[dict]],
    ) -> dict[str, torch.Tensor]:
        """Group detected keypoints by tag similarity."""
        import numpy as np

        persons = []
        used = [set() for _ in range(len(detections))]

        # Start from most confident detections
        all_dets = []
        for k, kp_list in enumerate(detections):
            for i, kp in enumerate(kp_list):
                all_dets.append((kp["score"], k, i, kp))

        all_dets.sort(reverse=True)

        for _, k, i, kp in all_dets:
            if i in used[k]:
                continue
            if len(persons) >= self.max_persons:
                break

            # Start new person
            person = [None] * len(detections)
            person[k] = kp
            used[k].add(i)
            ref_tag = kp["tag"]

            # Find matching keypoints for other joints
            for other_k in range(len(detections)):
                if other_k == k:
                    continue

                best_dist = self.tag_threshold
                best_idx = None

                for other_i, other_kp in enumerate(detections[other_k]):
                    if other_i in used[other_k]:
                        continue

                    dist = np.linalg.norm(ref_tag - other_kp["tag"])
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = other_i

                if best_idx is not None:
                    person[other_k] = detections[other_k][best_idx]
                    used[other_k].add(best_idx)

            persons.append(person)

        # Convert to tensor format
        if not persons:
            return {
                "keypoints": torch.empty((0, len(detections), 3)),
                "scores": torch.empty(0),
            }

        keypoints = torch.zeros((len(persons), len(detections), 3))
        for p_idx, person in enumerate(persons):
            for k_idx, kp in enumerate(person):
                if kp is not None:
                    keypoints[p_idx, k_idx] = torch.tensor([
                        kp["x"], kp["y"], kp["score"]
                    ])

        scores = keypoints[:, :, 2].mean(dim=1)

        return {
            "keypoints": keypoints,
            "scores": scores,
        }


class KeypointGrouping(nn.Module):
    """Simple keypoint grouping based on spatial proximity.

    For bottom-up pose estimation without tags.

    Args:
        num_keypoints: Number of keypoint types
        distance_threshold: Maximum distance for grouping
    """

    def __init__(
        self,
        num_keypoints: int = 17,
        distance_threshold: float = 50.0,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.distance_threshold = distance_threshold

    def forward(
        self,
        keypoints_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """Group keypoints by proximity.

        Args:
            keypoints_list: List of K tensors, each (N_k, 3) with [x, y, score]

        Returns:
            Grouped keypoints (P, K, 3) where P is number of persons
        """
        # Simple greedy grouping based on center of mass
        # For production, use more sophisticated methods
        raise NotImplementedError("Use AssociativeEmbeddingDecoder for multi-person")


class KeypointPostprocessor(nn.Module):
    """Complete keypoint detection postprocessor.

    Args:
        num_keypoints: Number of keypoint types
        decode_method: Heatmap decoding method
        flip_pairs: Pairs of keypoint indices to swap on horizontal flip
        target_size: Target output coordinate space
    """

    def __init__(
        self,
        num_keypoints: int = 17,
        decode_method: str = "soft_argmax",
        flip_pairs: list[tuple[int, int]] | None = None,
        target_size: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.flip_pairs = flip_pairs
        self.target_size = target_size

        self.decoder = HeatmapDecoder(method=decode_method)

    def forward(
        self,
        heatmaps: torch.Tensor,
        original_sizes: list[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Process keypoint heatmaps.

        Args:
            heatmaps: Heatmaps (B, K, H, W)
            original_sizes: Optional list of original image sizes

        Returns:
            Dict with 'keypoints' (B, K, 2) and 'scores' (B, K)
        """
        B, K, H, W = heatmaps.shape

        # Decode
        keypoints, scores = self.decoder(heatmaps)

        # Scale to target size or original sizes
        if original_sizes is not None:
            scaled_keypoints = []
            for i, (orig_h, orig_w) in enumerate(original_sizes):
                kp = keypoints[i].clone()
                kp[:, 0] = kp[:, 0] / W * orig_w
                kp[:, 1] = kp[:, 1] / H * orig_h
                scaled_keypoints.append(kp)
            keypoints = torch.stack(scaled_keypoints)
        elif self.target_size is not None:
            target_h, target_w = self.target_size
            keypoints[:, :, 0] = keypoints[:, :, 0] / W * target_w
            keypoints[:, :, 1] = keypoints[:, :, 1] / H * target_h

        return {
            "keypoints": keypoints,
            "scores": scores,
        }

