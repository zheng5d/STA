import argparse
from pathlib import Path

from tqdm import tqdm
from keyframe_select_util import extract_keyframes_to_dir as xtract_keyframes_to_dir


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v"}


def batch_extract(video_dir: Path, output_parent: Path) -> None:
    if not video_dir.exists() or not video_dir.is_dir():
        raise ValueError(f"视频目录不存在或不是目录: {video_dir}")

    output_parent.mkdir(parents=True, exist_ok=True)

    video_files = sorted(
        p for p in video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )

    if not video_files:
        print(f"未在目录中找到视频文件: {video_dir}")
        return

    total = len(video_files)
    print(f"共发现 {total} 个视频，开始提取关键帧...")

    for idx, video_path in enumerate(tqdm(video_files, desc="提取进度", unit="video"), start=1):
        out_dir = output_parent / video_path.stem
        try:
            tqdm.write(f"[{idx}/{total}] {video_path.name} -> {out_dir.name}")
            xtract_keyframes_to_dir(video_path, out_dir)
        except Exception as e:
            tqdm.write(f"❌ 处理失败: {video_path.name} | 错误: {e}")


    print("批量关键帧提取完成。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量提取视频关键帧")
    parser.add_argument(
        "--video_dir",
        type=Path,
        required=True,
        help="输入视频目录",
    )
    parser.add_argument(
        "--output_parent",
        type=Path,
        required=True,
        help="关键帧输出父目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch_extract(args.video_dir, args.output_parent)


if __name__ == "__main__":
    main()
