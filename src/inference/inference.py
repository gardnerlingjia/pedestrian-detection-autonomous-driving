import argparse

import cv2
import torch
from pathlib import Path
from shared.detection_utils import PEDESTRIAN_LABELS, CLASSES

VIDEO_LABELS = {
    1: "pedestrian",
    2: "rider",
    3: "car",
    4: "truck",
    5: "bus",
    6: "train",
    7: "motorcycle",
    8: "bicycle",
    9: "traffic light",
    10: "traffic sign",
}



def frame_to_tensor(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0


def prediction_to_numpy(pred):
    return {
        "boxes": pred["boxes"].detach().cpu().numpy().reshape(-1, 4),
        "scores": pred["scores"].detach().cpu().numpy().reshape(-1),
        "labels": pred["labels"].detach().cpu().numpy().reshape(-1),
    }


def draw_detections(frame_bgr, pred, score_thresh=0.5, pedestrians_only=False):
    frame = frame_bgr.copy()
    boxes = pred.get("boxes", [])
    scores = pred.get("scores", [])
    labels = pred.get("labels", [])

    for box, score, label in zip(boxes, scores, labels):
        score = float(score)
        label = int(label)

        if score < score_thresh:
            continue
        if pedestrians_only and label not in PEDESTRIAN_LABELS:
            continue

        x1, y1, x2, y2 = map(int, box)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1] - 1, x2)
        y2 = min(frame.shape[0] - 1, y2)

        is_pedestrian = label in PEDESTRIAN_LABELS
        color = (0, 255, 0) if is_pedestrian else (255, 200, 0)

        if 1 <= label <= len(CLASSES):
            label_name = CLASSES[label - 1]
        else:
            label_name = f"class_{label}"

        text = f"{label_name} {score:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        padding = 4

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        text_bg_x1 = x1
        text_bg_y2 = y1
        text_bg_x2 = x1 + text_w + 2 * padding
        text_bg_y1 = max(0, y1 - text_h - baseline - 2 * padding)

        if text_bg_y1 == 0:
            text_bg_y2 = min(frame.shape[0] - 1, text_h + baseline + 2 * padding)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), color, -1)

        text_x = text_bg_x1 + padding
        text_y = text_bg_y2 - baseline - padding if text_bg_y1 == 0 else text_bg_y2 - padding

        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return frame


def run_video_inference(
    model,
    video_path,
    output_path,
    score_thresh=0.5,
    pedestrians_only=False,
    max_frames=None,
    device=None,
    log=print,
):
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is not None and torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if isinstance(device, int) and 0 <= device < gpu_count:
            resolved_device = torch.device(f"cuda:{device}")
        else:
            resolved_device = torch.device("cpu")
            log(f"Requested GPU index {device} not available, falling back to CPU.")
    else:
        resolved_device = torch.device("cpu")
        if device is not None:
            log("CUDA not available, falling back to CPU.")

    model = model.to(resolved_device)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    processed = 0
    model.eval()

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            tensor = frame_to_tensor(frame).to(resolved_device)
            pred = model([tensor])[0]
            pred_np = prediction_to_numpy(pred)
            annotated = draw_detections(
                frame,
                pred_np,
                score_thresh=score_thresh,
                pedestrians_only=pedestrians_only,
            )
            writer.write(annotated)
            processed += 1

            if processed % 25 == 0:
                if total_frames > 0:
                    log(f"processed {processed}/{total_frames} frames...")
                else:
                    log(f"processed {processed} frames...")

            if max_frames is not None and processed >= max_frames:
                break

    cap.release()
    writer.release()
    log(f"Saved annotated video to {output_path}")

    return {
        "output_path": str(output_path),
        "processed_frames": processed,
        "fps": fps,
        "width": width,
        "height": height,
        "device": str(resolved_device),
    }

from pathlib import Path
from tqdm import tqdm

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".m4v"}


def run_video_inference_batch(
    model,
    video_path,
    output_path,
    score_thresh=0.5,
    pedestrians_only=False,
    max_frames=None,
    device=None,
    log=print,
):
    video_path = Path(video_path)
    output_path = Path(output_path)

    if video_path.is_file():
        if output_path.exists() and output_path.is_dir():
            final_output = output_path / f"{video_path.stem}_annotated.mp4"
        else:
            final_output = output_path

        log(f"Processing single video: {video_path.name}")
        result = run_video_inference(
            model=model,
            video_path=video_path,
            output_path=final_output,
            score_thresh=score_thresh,
            pedestrians_only=pedestrians_only,
            max_frames=max_frames,
            device=device,
            log=log,
        )
        return [result]

    if not video_path.is_dir():
        raise FileNotFoundError(f"Input path is neither a file nor a directory: {video_path}")

    output_path.mkdir(parents=True, exist_ok=True)

    video_files = sorted(
        p for p in video_path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )

    if not video_files:
        raise RuntimeError(f"No video files found in directory: {video_path}")

    results = []

    for src in tqdm(video_files, desc="Videos", unit="video"):
        dst = output_path / f"{src.stem}_annotated.mp4"
        log(f"[{len(results)+1}/{len(video_files)}] Processing video: {src.name}")
        log(f"Output: {dst}")

        result = run_video_inference(
            model=model,
            video_path=src,
            output_path=dst,
            score_thresh=score_thresh,
            pedestrians_only=pedestrians_only,
            max_frames=max_frames,
            device=device,
            log=log,
        )

        result["input_path"] = str(src)
        results.append(result)

    log(f"Finished processing {len(results)} video(s).")
    return results

def go(args):

    model_path = args.model_path



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="inference")

    parser.add_argument(
        "--run_name", type=str,
        required=False,
        default="",
        help="Pipeline group id propagated from the root orchestrator"
    )

    parser.add_argument(
        "--source", type=str,
        required=True,
        help="Inference source: local image/video path, directory, webcam index (0), or RTSP/HTTP stream URL"
    )

    parser.add_argument(
        "--output_dir", type=str,
        required=True,
        help="Output directory for annotated frames or images"
    )

    parser.add_argument(
        "--model_path", type=str,
        required=True,
        help="Path or URI to the model checkpoint (.pt file). URI can be mlflow version path e.g., 'models:/pedestrian_detection/1' or local path e.g., 'Models/frcnn_mobilenet_epoch_15.pt'"
    )

    parser.add_argument(
        "--conf_threshold", type=float,
        required=True,
        help="Minimum detection confidence to annotate"
    )

    parser.add_argument(
        "--device", type=int,
        required=True,
        help="GPU device index"
    )

    args = parser.parse_args()

    go(args)