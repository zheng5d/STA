from pathlib import Path
import argparse
from tqdm import tqdm

from extract_visual_feature import (
    SpatialFeatureExtractor,
    extract_visual_feature_from_image_folder_with_extractor,
)


def batch_extract_from_parent_folder(
    parent_folder: str,
    output_dir: str,
    model_name: str = "google/vit-base-patch16-224",
    device: str = "cuda",
) -> None:
    parent_path = Path(parent_folder)
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_folders = sorted([p for p in parent_path.iterdir() if p.is_dir()])
    print(f"发现 {len(image_folders)} 个图片文件夹")
    print("正在加载 ViT 模型（仅一次）...")
    extractor = SpatialFeatureExtractor(model_name=model_name, device=device)
    print("模型加载完成，开始批量提取")

    success = 0
    failed = 0
    for folder in tqdm(image_folders, desc="提取视觉特征"):
        try:
            extract_visual_feature_from_image_folder_with_extractor(
                image_folder=str(folder),
                output_dir=str(save_dir),
                extractor=extractor,
            )
            success += 1
        except Exception as e:
            failed += 1
            print(f"\n处理失败: {folder.name}, 错误: {e}")

    print(f"完成: 成功 {success} 个, 失败 {failed} 个")
    print(f"输出目录: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量提取图片文件夹的 ViT 特征")
    parser.add_argument("--parent_folder", type=str, required=True, help="包含多个图片文件夹的父目录")
    parser.add_argument("--output_dir", type=str, required=True, help="特征输出目录")
    parser.add_argument("--model_name", type=str, default="google/vit-base-patch16-224", help="ViT 模型路径或名称")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备，如 cuda 或 cpu")
    args = parser.parse_args()

    batch_extract_from_parent_folder(
        parent_folder=args.parent_folder,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
    )
