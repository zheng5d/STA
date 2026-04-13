from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import ViTImageProcessor, ViTModel


class SpatialFeatureExtractor:
    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = torch.device(device)
        self.processor = ViTImageProcessor.from_pretrained(model_name)
        self.model = ViTModel.from_pretrained(
            model_name,
            add_pooling_layer=False,
        ).to(self.device)
        self.model.eval()

    def batch_extract(self, frames: list[np.ndarray]) -> np.ndarray:
        images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        return outputs.last_hidden_state[:, 0, :].cpu().numpy()


def _load_frames_from_image_folder(image_folder: str) -> tuple[Path, list[np.ndarray]]:
    image_dir = Path(image_folder)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in image_exts])
    if not image_files:
        raise ValueError(f"未在目录中找到图片: {image_folder}")

    frames = []
    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        frames.append(frame)

    if not frames:
        raise ValueError(f"图片读取失败，无法提取特征: {image_folder}")

    return image_dir, frames


def extract_visual_feature_from_image_folder_with_extractor(
    image_folder: str,
    output_dir: str,
    extractor: SpatialFeatureExtractor,
) -> str:
    image_dir, frames = _load_frames_from_image_folder(image_folder)
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    features = extractor.batch_extract(frames)
    video_name = image_dir.name
    save_path = save_dir / f"{video_name}.npy"
    np.save(str(save_path), features)

    return str(save_path)


def extract_visual_feature_from_image_folder(
    image_folder: str,
    output_dir: str,
    model_name: str = "google/vit-base-patch16-224",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> str:
    """
    输入图片文件夹和输出文件夹，提取所有图片的 ViT 特征并保存为:
    output_dir / {image_folder_name}.npy
    """
    extractor = SpatialFeatureExtractor(model_name=model_name, device=device)
    return extract_visual_feature_from_image_folder_with_extractor(
        image_folder=image_folder,
        output_dir=output_dir,
        extractor=extractor,
    )
