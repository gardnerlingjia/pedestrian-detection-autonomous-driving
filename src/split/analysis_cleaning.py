import json
from pathlib import Path
from typing import Iterable, List, Set, Tuple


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
    source_annotations_path: Path,
    output_annotations_path: Path,
    pre_clean_image_count: int,
    pre_clean_annotation_count: int,
) -> List[str]:
    with source_annotations_path.open("r", encoding="utf-8") as f:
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

    with output_annotations_path.open("w", encoding="utf-8") as f:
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