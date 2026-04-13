import cv2
import numpy as np
from pathlib import Path
from typing import Union, List, Dict

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None


class KeyFrameExtractor:
    def __init__(
        self,
        diff_method: str = "histogram",
        threshold: float = 0.3,
        resize_factor: float = 0.5
    ):
        """
        初始化关键帧提取器
        :param diff_method: 差异计算方法（"histogram" 或 "ssim"）
        :param threshold: 判定为关键帧的阈值
        :param resize_factor: 缩放因子（0-1之间）
        """
        self.diff_method = diff_method
        self.threshold = threshold
        self.resize_factor = resize_factor

    def forward(self, video_path: Union[str, Path]) -> List[Dict]:
        """
        提取关键帧
        :param video_path: 输入视频路径
        :return: 关键帧信息列表
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        keyframes = []
        prev_frame = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            processed_frame = self._preprocess_frame(frame)

            if prev_frame is None:
                keyframes.append({
                    "frame": frame,
                    "timestamp": timestamp,
                    "frame_num": frame_num
                })
                prev_frame = processed_frame
                continue

            diff = self._calculate_diff(prev_frame, processed_frame)
            if diff > self.threshold:
                keyframes.append({
                    "frame": frame,
                    "timestamp": timestamp,
                    "frame_num": frame_num
                })
                prev_frame = processed_frame

        cap.release()
        return keyframes

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.resize_factor != 1.0:
            frame = cv2.resize(
                frame, None,
                fx=self.resize_factor,
                fy=self.resize_factor
            )

        if self.diff_method == "ssim":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif self.diff_method == "histogram":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return frame

    def _calculate_diff(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        if self.diff_method == "histogram":
            hist1 = cv2.calcHist(
                [frame1], [0, 1, 2], None,
                [16, 8, 8], [0, 180, 0, 256, 0, 256]
            )
            hist2 = cv2.calcHist(
                [frame2], [0, 1, 2], None,
                [16, 8, 8], [0, 180, 0, 256, 0, 256]
            )
            cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
            return cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)

        elif self.diff_method == "ssim":
            if ssim is None:
                raise ImportError("当前环境未安装 scikit-image，无法使用 ssim 模式")
            return 1.0 - ssim(frame1, frame2, full=True)[0]

        else:
            raise ValueError(f"Unsupported method: {self.diff_method}")


def extract_keyframes(
    video_path: Union[str, Path],
    diff_method: str = "histogram",
    threshold: float = 0.3,
    resize_factor: float = 0.5
) -> List[Dict]:
    """
    对外提供的关键帧提取函数，可被其他文件直接调用

    :param video_path: 视频路径
    :param diff_method: 差异计算方法
    :param threshold: 阈值
    :param resize_factor: 缩放因子
    :return: 关键帧列表
    """
    extractor = KeyFrameExtractor(
        diff_method=diff_method,
        threshold=threshold,
        resize_factor=resize_factor
    )
    return extractor.forward(video_path)


def save_keyframes(
    keyframes: List[Dict],
    output_dir: Union[str, Path]
) -> None:
    """
    保存关键帧到指定目录

    :param keyframes: extract_keyframes 返回的关键帧列表
    :param output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, frame_info in enumerate(keyframes, start=1):
        filename = f"keyframe_{frame_info['frame_num']:05d}_{frame_info['timestamp']:.2f}s.jpg"
        filepath = output_dir / filename
        cv2.imwrite(str(filepath), frame_info["frame"])
        print(f"\r已保存 {i}/{len(keyframes)} 关键帧", end="")

    print(f"\n✅ 关键帧提取完成！共保存 {len(keyframes)} 帧到：{output_dir.resolve()}")


def extract_keyframes_to_dir(video_path: Union[str, Path], output_dir: Union[str, Path]) -> None:
    keyframes = extract_keyframes(
        video_path=video_path,
        diff_method="histogram",
        threshold=0.3,
        resize_factor=0.5
    )

    save_keyframes(keyframes, output_dir)

