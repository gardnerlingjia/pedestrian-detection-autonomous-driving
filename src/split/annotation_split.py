import argparse
from copy import deepcopy
import json
from collections import defaultdict
from pathlib import Path
import random
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from shared.helpers import abs_path
from analysis_cleaning import (
    collect_annotation_categories,
    collect_annotation_filenames,
    collect_image_files,
    load_annotation_info,
    print_list_section,
    print_metric,
    print_section,
    print_text_metric,
    remove_images_with_empty_objects,
    validate_annotation_objects,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ANNOTATIONS = PROJECT_ROOT / "clean_data" / "annotations.json"
DEFAULT_CLEANED_ANNOTATIONS_NAME = "annotations_clean.json"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "Students" / "Student_Data" / "images" / "images"

SPLIT_MANIFESTS = [
    ("Train", "annotations_train.json", 0.8),
    ("Validate", "annotations_validate.json", 0.1),
    ("Test", "annotations_test.json", 0.1),
]


def load_split_summaries(base_dir: Path) -> List[Tuple[str, int, List[str], Path]]:
    summaries: List[Tuple[str, int, List[str], Path]] = []

    for split_name, filename, _ in SPLIT_MANIFESTS:
        split_path = base_dir / filename
        if not split_path.exists():
            continue

        with split_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        images = data.get("images", [])
        image_count = len(images) if isinstance(images, list) else 0
        categories = {
            obj.get("category").strip()
            for item in images
            if isinstance(item, dict)
            for obj in item.get("objects", [])
            if isinstance(obj, dict)
            and isinstance(obj.get("category"), str)
            and obj.get("category").strip()
        }

        summaries.append((split_name, image_count, sorted(categories), split_path))

    return summaries


def build_split_sizes(total_images: int, ratios: List[float]) -> List[int]:
    raw_sizes = [total_images * ratio for ratio in ratios]
    split_sizes = [int(size) for size in raw_sizes]
    remainder = total_images - sum(split_sizes)

    fractional_parts = sorted(
        enumerate(raw_sizes),
        key=lambda item: (-(item[1] - int(item[1])), item[0]),
    )

    for index, _ in fractional_parts[:remainder]:
        split_sizes[index] += 1

    return split_sizes


def generate_split_manifests(annotations_path: Path) -> None:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    if not isinstance(images, list):
        raise ValueError("annotations.json must contain an images list")

    info = data.get("info", {})
    seed = info.get("random_seed", 42) if isinstance(info, dict) else 42
    if not isinstance(seed, int):
        seed = 42

    shuffled_images = [deepcopy(item) for item in images if isinstance(item, dict)]
    random.Random(seed).shuffle(shuffled_images)

    split_image_sizes = build_split_sizes(
        len(shuffled_images),
        [ratio for _, _, ratio in SPLIT_MANIFESTS],
    )

    # Build per-category object-count targets for each split (80/10/10).
    category_totals: Dict[str, int] = defaultdict(int)
    image_category_counts: List[Dict[str, int]] = []
    for item in shuffled_images:
        per_image_counts: Dict[str, int] = defaultdict(int)
        objects = item.get("objects", []) if isinstance(item, dict) else []
        if isinstance(objects, list):
            for obj in objects:
                if not isinstance(obj, dict):
                    continue
                category = obj.get("category")
                if not isinstance(category, str) or not category.strip():
                    continue
                normalized_category = category.strip().lower()
                per_image_counts[normalized_category] += 1
                category_totals[normalized_category] += 1
        image_category_counts.append(dict(per_image_counts))

    category_targets: Dict[str, List[int]] = {
        category: build_split_sizes(total, [ratio for _, _, ratio in SPLIT_MANIFESTS])
        for category, total in category_totals.items()
    }

    split_images: List[List[dict]] = [[] for _ in SPLIT_MANIFESTS]
    split_image_counts = [0 for _ in SPLIT_MANIFESTS]
    split_category_counts: List[Dict[str, int]] = [defaultdict(int) for _ in SPLIT_MANIFESTS]

    for item, per_image_counts in zip(shuffled_images, image_category_counts):
        available_splits = [
            index
            for index in range(len(SPLIT_MANIFESTS))
            if split_image_counts[index] < split_image_sizes[index]
        ]

        # Fallback when all image targets are reached due to rounding edge cases.
        if not available_splits:
            available_splits = list(range(len(SPLIT_MANIFESTS)))

        scored_candidates = []
        for split_index in available_splits:
            score = 0
            for category, image_count_for_category in per_image_counts.items():
                target_for_split = category_targets.get(category, [0, 0, 0])[split_index]
                current_for_split = split_category_counts[split_index].get(category, 0)
                deficit = max(0, target_for_split - current_for_split)
                if deficit > 0:
                    score += min(deficit, image_count_for_category)

            remaining_image_slots = split_image_sizes[split_index] - split_image_counts[split_index]
            scored_candidates.append((score, remaining_image_slots, -split_index, split_index))

        best_split_index = max(scored_candidates)[3]

        split_images[best_split_index].append(item)
        split_image_counts[best_split_index] += 1
        for category, image_count_for_category in per_image_counts.items():
            split_category_counts[best_split_index][category] += image_count_for_category

    output_dir = annotations_path.parent
    for split_index, (split_name, filename, ratio) in enumerate(SPLIT_MANIFESTS):
        split_images_for_manifest = deepcopy(split_images[split_index])

        split_data = {
            key: deepcopy(value)
            for key, value in data.items()
            if key != "images"
        }
        split_data["images"] = split_images_for_manifest

        split_info = split_data.get("info", {})
        if not isinstance(split_info, dict):
            split_info = {}
        split_info = deepcopy(split_info)
        split_info["split_name"] = split_name.lower()
        split_info["split_ratio"] = ratio
        split_info["split_seed"] = seed
        split_info["split_images_count"] = len(split_images_for_manifest)
        split_data["info"] = split_info

        split_path = output_dir / filename
        with split_path.open("w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
            f.write("\n")


def count_object_categories(annotations_path: Path) -> List[Tuple[str, int]]:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    if not isinstance(images, list):
        return []

    counts = {}
    for item in images:
        if not isinstance(item, dict):
            continue

        objects = item.get("objects", [])
        if not isinstance(objects, list):
            continue

        for obj in objects:
            if not isinstance(obj, dict):
                continue

            category = obj.get("category")
            if not isinstance(category, str) or not category.strip():
                continue

            normalized_category = category.strip().lower()
            counts[normalized_category] = counts.get(normalized_category, 0) + 1

    return sorted(counts.items(), key=lambda item: item[0])


def go(args):

    source_annot_path = abs_path(Path(args.annotations))
    image_dir_path = abs_path(Path(args.images_dir))

    if not source_annot_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {source_annot_path}")
    if not image_dir_path.exists():
        raise FileNotFoundError(f"Images folder not found: {image_dir_path}")
    if not image_dir_path.is_dir():
        raise NotADirectoryError(f"Images path is not a directory: {image_dir_path}")

    pre_clean_annotation_names = collect_annotation_filenames(source_annot_path)
    image_names = collect_image_files(image_dir_path, args.extensions)

    should_remove_empty_objects = not args.check_only
    cleaned_annot_path = source_annot_path.parent / DEFAULT_CLEANED_ANNOTATIONS_NAME
    active_annot_path = source_annot_path

    removed_filenames: List[str] = []
    if should_remove_empty_objects:
        removed_filenames = remove_images_with_empty_objects(
            source_annotations_path=source_annot_path,
            output_annotations_path=cleaned_annot_path,
            pre_clean_image_count=len(image_names),
            pre_clean_annotation_count=len(pre_clean_annotation_names),
        )
        active_annot_path = cleaned_annot_path

    annotation_names = collect_annotation_filenames(active_annot_path)
    annotation_categories = collect_annotation_categories(active_annot_path)
    annotation_info = load_annotation_info(active_annot_path)
    empty_objects_filenames, missing_objects_filenames, missing_category_records = validate_annotation_objects(
        active_annot_path
    )

    not_mapped_in_annotations = image_names - annotation_names
    mapped_but_missing_in_folder = annotation_names - image_names

    print("Medallion Architecture Data Quality Report")
    print("=" * 42)
    print(f"Source annotations file: {source_annot_path}")
    if should_remove_empty_objects:
        print(f"Cleaned annotations file: {active_annot_path}")
    else:
        print(f"Working annotations file: {active_annot_path}")
    print(f"Images folder:    {image_dir_path}")

    print("\n[Bronze] Raw Inventory Layer")
    print("-" * 28)
    print_metric("Images found in the files:", len(image_names))
    print_metric("Images mapped in annotations:", len(annotation_names))

    print(f"\nImages present in folder but NOT mapped in annotations.json: {len(not_mapped_in_annotations)}")
    print_section("Images mapped in annotations.json but MISSING in folder", mapped_but_missing_in_folder)

    if should_remove_empty_objects and removed_filenames:
        pre_clean_image_files_count = annotation_info.get("pre_clean_image_files_count", len(image_names))
        pre_clean_mapped_annotations_count = annotation_info.get(
            "pre_clean_mapped_annotations_count", len(pre_clean_annotation_names)
        )
        print("\n[Silver] Cleaned Validation Layer")
        print("-" * 33)
        print_metric("Image files found before cleaning:", pre_clean_image_files_count)
        print_metric("Annotation entries before cleaning:", pre_clean_mapped_annotations_count)
        print_list_section("Removed filenames with EMPTY objects", removed_filenames)
    else:
        print("\n[Silver] Cleaned Validation Layer")
        print("-" * 33)

    print_list_section("Filenames with MISSING or invalid objects field", missing_objects_filenames)
    if args.check_only:
        print_list_section("Filenames with EMPTY objects list", empty_objects_filenames)
    print_list_section("Object entries with missing category", missing_category_records)

    category_counts = count_object_categories(active_annot_path)
    print("\nCategory object counts before splitting:")
    if category_counts:
        for category_name, category_count in category_counts:
            print(f"- {category_name}: {category_count}")
    else:
        print("- None")

    generate_split_manifests(active_annot_path)
    split_summaries = load_split_summaries(active_annot_path.parent)

    print("\n[Gold] Curated Output Layer")
    print("-" * 27)
    print_text_metric(
        "Created split annotations:",
        "YES" if len(split_summaries) == 3 else "NO",
    )
    print_metric("Total filenames after cleaning:", len(annotation_names))
    print_text_metric("Categories after cleaning:", ", ".join(annotation_categories) if annotation_categories else "None")

    if split_summaries:
        print("\nFiles created:")
        for _, _, _, split_path in split_summaries:
            print(f"- {split_path}")

        print("\nSplit sizes:")
        for split_name, image_count, _, _ in split_summaries:
            percentage = "80%" if split_name == "Train" else "10%"
            print(f"{split_name}: {image_count} images ({percentage})")

        print("\nCategory coverage check:")
        for split_name, _, categories, _ in split_summaries:
            category_text = ", ".join(categories) if categories else "None"
            print(f"{split_name} contains categories: {category_text}")

    remaining_issues = len(missing_objects_filenames) + len(missing_category_records)
    if args.check_only:
        remaining_issues += len(empty_objects_filenames)
    print_metric("Remaining validation issues:", remaining_issues)
    print(f"Dataset ready for next stage: {'YES' if remaining_issues == 0 else 'NO'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare image filenames in a folder against filenames listed in annotations.json."
        )
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
        help="Path to annotations.json",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Path to folder containing image files",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".jpg", ".jpeg", ".png"],
        help="Image file extensions to include",
    )
    parser.add_argument(
        "--remove-empty-objects",
        action="store_true",
        help="Deprecated: empty-object entries are removed by default unless --check-only is used.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only report issues without removing image entries that have an empty objects list.",
    )

    args = parser.parse_args()

    go(args)

if __name__ == "__main__":
    main()
