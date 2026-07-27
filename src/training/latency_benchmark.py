import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import torch
import torchvision.transforms.functional as TF


def load_image_paths(
    annotations_path: Path,
    images_dir: Path,
    max_images: int,
) -> list[Path]:
    if not annotations_path.exists():
        raise FileNotFoundError(
            f"Annotations file not found: {annotations_path}"
        )

    if not images_dir.exists():
        raise FileNotFoundError(
            f"Images directory not found: {images_dir}"
        )

    with annotations_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    image_paths: list[Path] = []

    for item in data.get("images", []):
        filename = item.get("filename")
        if not filename:
            continue

        image_path = images_dir / filename

        if image_path.exists():
            image_paths.append(image_path)

        if max_images > 0 and len(image_paths) >= max_images:
            break

    if not image_paths:
        raise RuntimeError(
            "No usable images found. Check annotations and images directory."
        )

    return image_paths


def load_model(
    model_path: Path,
    device: torch.device,
):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")
    model = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    model.to(device)
    model.eval()

    return model


def load_image_tensor(
    image_path: Path,
    device: torch.device,
) -> torch.Tensor:
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = TF.to_tensor(image).to(device)

    return tensor


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_model(
    model,
    image_paths: list[Path],
    device: torch.device,
    warmup_runs: int,
    repeat_runs: int,
) -> list[float]:
    first_tensor = load_image_tensor(image_paths[0], device)

    print(f"Warm-up runs: {warmup_runs}")

    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model([first_tensor])

    synchronize(device)

    latencies_ms: list[float] = []

    print(
        f"Benchmarking {len(image_paths)} images "
        f"with {repeat_runs} repeat(s)..."
    )

    with torch.inference_mode():
        for repeat in range(repeat_runs):
            for index, image_path in enumerate(image_paths, start=1):
                image_tensor = load_image_tensor(image_path, device)

                synchronize(device)
                start_time = time.perf_counter()

                _ = model([image_tensor])

                synchronize(device)
                elapsed_seconds = time.perf_counter() - start_time

                latency_ms = elapsed_seconds * 1000.0
                latencies_ms.append(latency_ms)

                if index % 20 == 0:
                    print(
                        f"Repeat {repeat + 1}/{repeat_runs}: "
                        f"processed {index}/{len(image_paths)} images"
                    )

    return latencies_ms


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile of empty list.")

    sorted_values = sorted(values)

    index = int(
        round(
            (percentile_value / 100.0)
            * (len(sorted_values) - 1)
        )
    )

    return sorted_values[index]


def calculate_metrics(
    latencies_ms: list[float],
) -> dict[str, float]:
    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    std_ms = statistics.pstdev(latencies_ms)
    min_ms = min(latencies_ms)
    max_ms = max(latencies_ms)
    p90_ms = percentile(latencies_ms, 90)
    p95_ms = percentile(latencies_ms, 95)

    fps_from_mean = 1000.0 / mean_ms
    fps_from_median = 1000.0 / median_ms

    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "std_ms": std_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "p90_ms": p90_ms,
        "p95_ms": p95_ms,
        "fps_mean": fps_from_mean,
        "fps_median": fps_from_median,
    }


def save_results(
    output_path: Path,
    model_path: Path,
    device: torch.device,
    image_count: int,
    repeat_runs: int,
    metrics: dict[str, float],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = output_path.exists()

    row = {
        "model": model_path.name,
        "device": str(device),
        "images": image_count,
        "repeats": repeat_runs,
        **metrics,
    }

    with output_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys()),
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure object-detection model latency and FPS "
            "on CPU or GPU."
        )
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the full PyTorch .pt model.",
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("Student_Data/annotations.json"),
        help="Annotations JSON used to select benchmark images.",
    )

    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("Student_Data/images"),
        help="Directory containing input images.",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device used for inference.",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=100,
        help="Number of unique images to test.",
    )

    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Warm-up passes before timing.",
    )

    parser.add_argument(
        "--repeat-runs",
        type=int,
        default=1,
        help="Number of times to repeat the full image set.",
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/latency_results.csv"),
        help="CSV file for accumulated results.",
    )

    args = parser.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested, but torch.cuda.is_available() is False."
            )
        device = torch.device("cuda")
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    print(f"Selected device: {device}")
    print(f"PyTorch version: {torch.__version__}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(
            f"CPU threads: {torch.get_num_threads()}"
        )

    image_paths = load_image_paths(
        annotations_path=args.annotations,
        images_dir=args.images_dir,
        max_images=args.max_images,
    )

    model = load_model(args.model, device)

    latencies_ms = benchmark_model(
        model=model,
        image_paths=image_paths,
        device=device,
        warmup_runs=args.warmup_runs,
        repeat_runs=args.repeat_runs,
    )

    metrics = calculate_metrics(latencies_ms)

    print("\n" + "=" * 60)
    print("LATENCY BENCHMARK RESULT")
    print("=" * 60)
    print(f"Model:          {args.model.name}")
    print(f"Device:         {device}")
    print(f"Unique images:  {len(image_paths)}")
    print(f"Total timings:  {len(latencies_ms)}")
    print(f"Mean latency:   {metrics['mean_ms']:.2f} ms/image")
    print(f"Median latency: {metrics['median_ms']:.2f} ms/image")
    print(f"P90 latency:    {metrics['p90_ms']:.2f} ms/image")
    print(f"P95 latency:    {metrics['p95_ms']:.2f} ms/image")
    print(f"Std deviation:  {metrics['std_ms']:.2f} ms")
    print(f"Mean FPS:       {metrics['fps_mean']:.2f}")
    print(f"Median FPS:     {metrics['fps_median']:.2f}")
    print("=" * 60)

    save_results(
        output_path=args.output_csv,
        model_path=args.model,
        device=device,
        image_count=len(image_paths),
        repeat_runs=args.repeat_runs,
        metrics=metrics,
    )

    print(f"Results appended to: {args.output_csv}")


if __name__ == "__main__":
    main()