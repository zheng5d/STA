from pathlib import Path
import argparse
import torch
from tqdm import tqdm

from extract_i3d import I3DFeatureExtractor


def batch_extract_from_folder(
    input_dir: str,
    output_dir: str,
    weight_path: str,
    num_frames: int = 256,
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_exts = {".mp4", ".avi", ".mov", ".mkv"}

    video_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in video_exts]
    )

    if not video_files:
        raise ValueError(f"未在目录中找到视频文件: {input_dir}")

    # 只初始化一次模型
    extractor = I3DFeatureExtractor(weight_path=weight_path, device=device)

    print(f"发现 {len(video_files)} 个视频，开始提取 I3D 特征...")

    for video_path in tqdm(video_files, desc="处理视频"):
        try:
            extractor.extract_and_save(
                video_path=str(video_path),
                output_dir=str(output_dir),
                num_frames=num_frames,
            )
        except Exception as e:
            print(f"处理失败: {video_path.name}，错误: {e}")

    print(f"处理完成，特征保存目录: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="批量提取文件夹中视频的 I3D 特征")
    parser.add_argument("--input_dir", type=str, required=True, help="输入视频目录")
    parser.add_argument("--output_dir", type=str, required=True, help="特征输出目录")
    parser.add_argument("--weight_path", type=str, required=True, help="I3D 权重路径")
    parser.add_argument("--num_frames", type=int, default=256, help="采样帧数，默认 256")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help='运行设备，例如 "cuda:0" 或 "cpu"',
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    batch_extract_from_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        weight_path=args.weight_path,
        num_frames=args.num_frames,
        device=args.device,
    )