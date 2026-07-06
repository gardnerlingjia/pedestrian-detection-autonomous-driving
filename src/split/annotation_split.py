import argparse
from copy import deepcopy
import json
import random
from pathlib import Path
from typing import Iterable, List, Set, Tuple

from shared.helpers import abs_path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_ANNOTATIONS = SCRIPT_DIR / "annotations.json"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "Students" / "Student_Data" / "images" / "images"
SPLIT_MANIFESTS = [
    ("Train", "annotations_train.json", 0.8),
    ("Validate", "annotations_validate.json", 0.1),
    ("Test", "annotations_test.json", 0.1),
]


def normalize_filename(name: str) -> str:
    return name.strip().replace('\\', '/').lower()


def collect_image_files(images_dir: Path, extensions: Iterable[str]) -> Set[str]:
    exts = {ext.lower().strip() for ext in extensions}
    files: Set[str] = set()

    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in exts:
            files.add(normalize_filename(p.name))

    return files


def collect_annotation_filenames(annotations_path: Path) -> Set[str]:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    names: Set[str] = set()

    for item in images:
        filename = item.get("filename")
        if isinstance(filename, str) and filename.strip():
            names.add(normalize_filename(filename))

    return names


def collect_annotation_categories(annotations_path: Path) -> List[str]:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    categories = {
        obj.get("category").strip()
        for item in images
        if isinstance(item, dict)
        for obj in item.get("objects", [])
        if isinstance(obj, dict)
        and isinstance(obj.get("category"), str)
        and obj.get("category").strip()
    }

    return sorted(categories)


def load_annotation_info(annotations_path: Path) -> dict:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    return info if isinstance(info, dict) else {}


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

    split_sizes = build_split_sizes(
        len(shuffled_images),
        [ratio for _, _, ratio in SPLIT_MANIFESTS],
    )

    output_dir = annotations_path.parent
    start_index = 0

    for (split_name, filename, ratio), split_size in zip(SPLIT_MANIFESTS, split_sizes):
        end_index = start_index + split_size
        split_images = deepcopy(shuffled_images[start_index:end_index])
        start_index = end_index

        split_data = {
            key: deepcopy(value)
            for key, value in data.items()
            if key != "images"
        }
        split_data["images"] = split_images

        split_info = split_data.get("info", {})
        if not isinstance(split_info, dict):
            split_info = {}
        split_info = deepcopy(split_info)
        split_info["split_name"] = split_name.lower()
        split_info["split_ratio"] = ratio
        split_info["split_seed"] = seed
        split_info["split_images_count"] = len(split_images)
        split_data["info"] = split_info

        split_path = output_dir / filename
        with split_path.open("w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
            f.write("\n")


def validate_annotation_objects(
    annotations_path: Path,
) -> Tuple[List[str], List[str], List[str]]:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    empty_objects_filenames: List[str] = []
    missing_objects_filenames: List[str] = []
    missing_category_records: List[str] = []

    for item in images:
        filename = item.get("filename")
        display_name = filename.strip() if isinstance(filename, str) and filename.strip() else "<missing filename>"
        image_id = item.get("image_id", "<missing image_id>")

        if "objects" not in item:
            missing_objects_filenames.append(display_name)
            continue

        objects = item.get("objects")
        if not isinstance(objects, list):
            missing_objects_filenames.append(display_name)
            continue

        if len(objects) == 0:
            empty_objects_filenames.append(display_name)
            continue

        for obj_index, obj in enumerate(objects):
            if not isinstance(obj, dict):
                missing_category_records.append(
                    f"{display_name} (image_id={image_id}, object_index={obj_index}, reason=object is not a dict)"
                )
                continue

            category = obj.get("category")
            if not isinstance(category, str) or not category.strip():
                missing_category_records.append(
                    f"{display_name} (image_id={image_id}, object_index={obj_index}, reason=missing category)"
                )

    return (
        sorted(set(empty_objects_filenames)),
        sorted(set(missing_objects_filenames)),
        sorted(missing_category_records),
    )


def remove_images_with_empty_objects(
    annotations_path: Path,
    pre_clean_image_count: int,
    pre_clean_annotation_count: int,
) -> List[str]:
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    if not isinstance(images, list):
        return []

    kept_images = []
    removed_filenames: List[str] = []

    for item in images:
        objects = item.get("objects") if isinstance(item, dict) else None
        if isinstance(objects, list) and len(objects) == 0:
            filename = item.get("filename") if isinstance(item, dict) else None
            if isinstance(filename, str) and filename.strip():
                removed_filenames.append(filename.strip())
            else:
                removed_filenames.append("<missing filename>")
            continue
        kept_images.append(item)

    data["images"] = kept_images
    if not isinstance(data.get("info"), dict):
        data["info"] = {}

    info = data["info"]
    existing_pre_clean_image_count = info.get("pre_clean_image_files_count")
    existing_pre_clean_annotation_count = info.get("pre_clean_mapped_annotations_count")

    original_image_count = (
        existing_pre_clean_image_count
        if isinstance(existing_pre_clean_image_count, int)
        else pre_clean_image_count
    )
    original_annotation_count = max(
        existing_pre_clean_annotation_count if isinstance(existing_pre_clean_annotation_count, int) else 0,
        pre_clean_annotation_count,
        pre_clean_image_count,
    )

    info["total_images"] = len(kept_images)
    info["pre_clean_image_files_count"] = original_image_count
    info["pre_clean_mapped_annotations_count"] = original_annotation_count
    info["post_clean_mapped_annotations_count"] = len(kept_images)
    info["removed_empty_objects_count"] = len(removed_filenames)

    with annotations_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return sorted(removed_filenames)


def print_section(title: str, items: Set[str]) -> None:
    print(f"\n{title} ({len(items)}):")
    if not items:
        print("  None")
        return
    for name in sorted(items):
        print(f"  {name}")


def print_list_section(title: str, items: List[str]) -> None:
    print(f"\n{title} ({len(items)}):")
    if not items:
        print("  None")
        return
    for item in items:
        print(f"  {item}")


def print_metric(label: str, value: int) -> None:
    print(f"{label:<45} {value}")


def print_text_metric(label: str, value: str) -> None:
    print(f"{label:<45} {value}")


def go(args):

    annot_path = abs_path(Path(args.annotations))
    image_dir_path = abs_path(Path(args.images_dir))

    if not annot_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {annot_path}")
    if not image_dir_path.exists():
        raise FileNotFoundError(f"Images folder not found: {image_dir_path}")
    if not image_dir_path.is_dir():
        raise NotADirectoryError(f"Images path is not a directory: {image_dir_path}")

    pre_clean_annotation_names = collect_annotation_filenames(annot_path)
    image_names = collect_image_files(image_dir_path, args.extensions)

    should_remove_empty_objects = not args.check_only

    removed_filenames: List[str] = []
    if should_remove_empty_objects:
        removed_filenames = remove_images_with_empty_objects(
            annot_path,
            pre_clean_image_count=len(image_names),
            pre_clean_annotation_count=len(pre_clean_annotation_names),
        )

    annotation_names = collect_annotation_filenames(annot_path)
    annotation_categories = collect_annotation_categories(annot_path)
    annotation_info = load_annotation_info(annot_path)
    empty_objects_filenames, missing_objects_filenames, missing_category_records = validate_annotation_objects(
        annot_path
    )

    not_mapped_in_annotations = image_names - annotation_names
    mapped_but_missing_in_folder = annotation_names - image_names

    print("Medallion Architecture Data Quality Report")
    print("=" * 42)
    print(f"Annotations file: {annot_path}")
    print(f"Images folder:    {image_dir_path}")

    print("\n[Bronze] Raw Inventory Layer")
    print("-" * 28)
    print_metric("Images found in the files:", len(image_names))
    print_metric("Images mapped in annotations:", len(annotation_names))

    print_section("Images present in folder but NOT mapped in annotations.json", not_mapped_in_annotations)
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

    generate_split_manifests(annot_path)
    split_summaries = load_split_summaries(annot_path.parent)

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
