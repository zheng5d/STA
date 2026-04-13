import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Optional

from pytorch_i3d import InceptionI3d


class I3DFeatureExtractor:
    def __init__(
        self,
        weight_path: str,
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        num_classes: int = 400,
        in_channels: int = 3,
    ):
        self.device = torch.device(device)
        self.model = InceptionI3d(num_classes, in_channels=in_channels)

        state_dict = torch.load(weight_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

        # 只对空间维做池化，保留时间维
        self.model.avg_pool = torch.nn.AvgPool3d(
            kernel_size=(1, 7, 7),
            stride=(1, 1, 1),
        )

        self.model.eval()
        self.model.to(self.device)

        self.features = {}
        self.model.avg_pool.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inputs, output):
        # output: (N, C, T, 1, 1) -> (N, C, T)
        self.features["avg_pool"] = output.squeeze(3).squeeze(3)

    @staticmethod
    def extract_frames(video_path: str, target_frames: int = 256) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None

        frame_indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
        frames = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)

        cap.release()

        while len(frames) < target_frames:
            if frames:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

        return np.array(frames, dtype=np.uint8)

    @staticmethod
    def preprocess_frames(frames: np.ndarray) -> np.ndarray:
        frames = frames.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (frames - mean) / std

    def extract_feature_from_video(
        self,
        video_path: str,
        num_frames: int = 256,
    ) -> np.ndarray:
        frames = self.extract_frames(video_path, num_frames)
        if frames is None:
            raise ValueError(f"无法读取视频: {video_path}")

        frames = self.preprocess_frames(frames)

        # (T, H, W, C) -> (1, C, T, H, W)
        inputs = (
            torch.as_tensor(frames, dtype=torch.float32)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            self.model(inputs)

        if "avg_pool" not in self.features:
            raise RuntimeError("未成功捕获 avg_pool 特征")

        # (1, C, T) -> (T, C)
        feature = self.features["avg_pool"].squeeze(0).permute(1, 0).cpu().numpy()
        return feature

    def save_feature(
        self,
        feature: np.ndarray,
        video_path: str,
        output_dir: str,
    ) -> str:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        video_name = Path(video_path).stem
        save_path = output_dir / f"{video_name}.npy"
        np.save(str(save_path), feature)

        return str(save_path)

    def extract_and_save(
        self,
        video_path: str,
        output_dir: str,
        num_frames: int = 256,
    ) -> str:
        feature = self.extract_feature_from_video(video_path, num_frames=num_frames)
        return self.save_feature(feature, video_path, output_dir)

