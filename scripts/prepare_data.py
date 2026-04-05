from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import struct
from collections import Counter, defaultdict
from pathlib import Path

SOF_MARKERS = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_output = project_root / "prepared"

    parser = argparse.ArgumentParser(
        description="Inspect the dataset and create training-ready manifests."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="Project root that contains train.csv, sample_submission.csv, train/, test/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Directory where prepared manifests and normalized image links will be created.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of stratified folds to create.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for fold assignment.",
    )
    return parser.parse_args()


def validate_paths(project_root: Path) -> dict[str, Path]:
    paths = {
        "train_csv": project_root / "train.csv",
        "sample_submission_csv": project_root / "sample_submission.csv",
        "train_dir": project_root / "train" / "train",
        "test_dir": project_root / "test" / "test",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required paths: {missing}")
    return paths


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def inspect_png(path: Path) -> tuple[str, int, int]:
    with path.open("rb") as handle:
        signature = handle.read(8)
        if signature != b"\x89PNG\r\n\x1a\n":
            raise ValueError("not_png")
        chunk_len = struct.unpack(">I", handle.read(4))[0]
        chunk_type = handle.read(4)
        if chunk_type != b"IHDR" or chunk_len < 13:
            raise ValueError("bad_png_header")
        width = struct.unpack(">I", handle.read(4))[0]
        height = struct.unpack(">I", handle.read(4))[0]
        return "png", width, height


def inspect_jpeg(path: Path) -> tuple[str, int, int]:
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError("not_jpeg")
        while True:
            prefix = handle.read(1)
            if not prefix:
                raise ValueError("unexpected_eof")
            if prefix != b"\xff":
                continue
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if not marker:
                raise ValueError("unexpected_eof")

            code = marker[0]
            if code in {0xD8, 0xD9}:
                continue

            segment_length_bytes = handle.read(2)
            if len(segment_length_bytes) != 2:
                raise ValueError("bad_segment")
            segment_length = struct.unpack(">H", segment_length_bytes)[0]
            if segment_length < 2:
                raise ValueError("bad_segment_length")

            if code in SOF_MARKERS:
                data = handle.read(5)
                if len(data) != 5:
                    raise ValueError("bad_sof_segment")
                height = struct.unpack(">H", data[1:3])[0]
                width = struct.unpack(">H", data[3:5])[0]
                return "jpeg", width, height

            handle.seek(segment_length - 2, os.SEEK_CUR)


def inspect_image(path: Path) -> tuple[str, int, int]:
    with path.open("rb") as handle:
        head = handle.read(8)

    if head.startswith(b"\xff\xd8"):
        return inspect_jpeg(path)
    if head == b"\x89PNG\r\n\x1a\n":
        return inspect_png(path)
    raise ValueError("unknown_image_type")


def infer_source_prefix(image_name: str) -> str:
    if "_img_" in image_name:
        return image_name.split("_img_", 1)[0]
    return image_name.split("_", 1)[0]


def canonical_extension(actual_format: str) -> str:
    if actual_format == "jpeg":
        return ".jpg"
    if actual_format == "png":
        return ".png"
    raise ValueError(f"Unsupported image format: {actual_format}")


def has_extension_mismatch(path: Path, actual_format: str) -> int:
    expected_extensions = {canonical_extension(actual_format)}
    if actual_format == "jpeg":
        expected_extensions.add(".jpeg")
    return int(path.suffix.lower() not in expected_extensions)


def assign_stratified_folds(records: list[dict[str, object]], folds: int, seed: int) -> None:
    if folds < 2:
        raise ValueError("--folds must be at least 2")

    by_label: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_label[int(record["label"])].append(index)

    rng = random.Random(seed)
    assignments: list[int | None] = [None] * len(records)
    for _, indices in sorted(by_label.items()):
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            assignments[index] = offset % folds

    for record, fold in zip(records, assignments):
        if fold is None:
            raise RuntimeError("Fold assignment failed")
        record["fold"] = fold
        record["split"] = "valid" if fold == 0 else "train"


def safe_link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"

    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def relative_to_root(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def build_train_records(
    project_root: Path,
    train_rows: list[dict[str, str]],
    train_dir: Path,
    normalized_train_dir: Path,
) -> tuple[list[dict[str, object]], list[str]]:
    train_files = {
        path.name for path in train_dir.iterdir() if path.is_file() and path.suffix.lower() == ".jpg"
    }
    csv_names = [row["image_name"] for row in train_rows]
    missing_files = [name for name in csv_names if name not in train_files]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} image files referenced by train.csv are missing"
        )

    records: list[dict[str, object]] = []
    for row in train_rows:
        image_name = row["image_name"]
        label = int(row["class"])
        original_path = train_dir / image_name
        actual_format, width, height = inspect_image(original_path)
        normalized_name = f"{original_path.stem}{canonical_extension(actual_format)}"
        prepared_path = normalized_train_dir / normalized_name

        records.append(
            {
                "image_name": image_name,
                "label": label,
                "split": "",
                "fold": -1,
                "source_prefix": infer_source_prefix(image_name),
                "actual_format": actual_format,
                "width": width,
                "height": height,
                "has_extension_mismatch": has_extension_mismatch(original_path, actual_format),
                "original_path": relative_to_root(original_path, project_root),
                "prepared_path": relative_to_root(prepared_path, project_root),
            }
        )

    unexpected_files = sorted(
        str(path.name) for path in train_dir.iterdir() if path.is_file() and path.name not in csv_names
    )
    return records, unexpected_files


def build_test_records(
    project_root: Path,
    sample_rows: list[dict[str, str]],
    test_dir: Path,
    normalized_test_dir: Path,
) -> tuple[list[dict[str, object]], list[str]]:
    expected_names = [f"{row['id']}.jpg" for row in sample_rows]
    test_files = {
        path.name for path in test_dir.iterdir() if path.is_file() and path.suffix.lower() == ".jpg"
    }
    missing_files = [name for name in expected_names if name not in test_files]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} image files referenced by sample_submission.csv are missing"
        )

    records: list[dict[str, object]] = []
    for row in sample_rows:
        image_id = row["id"]
        image_name = f"{image_id}.jpg"
        original_path = test_dir / image_name
        actual_format, width, height = inspect_image(original_path)
        normalized_name = f"{original_path.stem}{canonical_extension(actual_format)}"
        prepared_path = normalized_test_dir / normalized_name

        records.append(
            {
                "id": image_id,
                "image_name": image_name,
                "actual_format": actual_format,
                "width": width,
                "height": height,
                "has_extension_mismatch": has_extension_mismatch(original_path, actual_format),
                "original_path": relative_to_root(original_path, project_root),
                "prepared_path": relative_to_root(prepared_path, project_root),
            }
        )

    unexpected_files = sorted(
        str(path.name) for path in test_dir.iterdir() if path.is_file() and path.name not in expected_names
    )
    return records, unexpected_files


def materialize_prepared_tree(
    project_root: Path,
    train_records: list[dict[str, object]],
    test_records: list[dict[str, object]],
) -> Counter:
    methods: Counter[str] = Counter()
    for record in train_records + test_records:
        src = project_root / str(record["original_path"])
        dst = project_root / str(record["prepared_path"])
        methods[safe_link_or_copy(src, dst)] += 1
    return methods


def summarize_records(
    train_records: list[dict[str, object]],
    test_records: list[dict[str, object]],
    train_extras: list[str],
    test_extras: list[str],
    fold_count: int,
    seed: int,
    link_methods: Counter[str],
) -> dict[str, object]:
    train_label_counts = Counter(int(record["label"]) for record in train_records)
    train_format_counts = Counter(str(record["actual_format"]) for record in train_records)
    train_size_counts = Counter(
        f"{record['width']}x{record['height']}" for record in train_records
    )
    source_prefix_counts = Counter(str(record["source_prefix"]) for record in train_records)
    mismatch_by_label = Counter(
        int(record["label"]) for record in train_records if int(record["has_extension_mismatch"]) == 1
    )
    mismatch_by_source = Counter(
        str(record["source_prefix"])
        for record in train_records
        if int(record["has_extension_mismatch"]) == 1
    )

    fold_summary: dict[str, dict[str, int]] = {}
    for fold_index in range(fold_count):
        label_counts = Counter(
            int(record["label"]) for record in train_records if int(record["fold"]) == fold_index
        )
        fold_summary[str(fold_index)] = {
            "count": sum(label_counts.values()),
            "label_0": label_counts.get(0, 0),
            "label_1": label_counts.get(1, 0),
        }

    test_format_counts = Counter(str(record["actual_format"]) for record in test_records)
    test_size_counts = Counter(f"{record['width']}x{record['height']}" for record in test_records)

    return {
        "seed": seed,
        "folds": fold_count,
        "train": {
            "count": len(train_records),
            "label_counts": dict(sorted(train_label_counts.items())),
            "format_counts": dict(sorted(train_format_counts.items())),
            "image_size_counts": dict(sorted(train_size_counts.items())),
            "source_prefix_counts": dict(sorted(source_prefix_counts.items())),
            "extension_mismatch_count": sum(
                int(record["has_extension_mismatch"]) for record in train_records
            ),
            "extension_mismatch_by_label": dict(sorted(mismatch_by_label.items())),
            "extension_mismatch_by_source": dict(sorted(mismatch_by_source.items())),
            "fold_summary": fold_summary,
            "unexpected_extra_files": train_extras,
        },
        "test": {
            "count": len(test_records),
            "format_counts": dict(sorted(test_format_counts.items())),
            "image_size_counts": dict(sorted(test_size_counts.items())),
            "extension_mismatch_count": sum(
                int(record["has_extension_mismatch"]) for record in test_records
            ),
            "unexpected_extra_files": test_extras,
        },
        "prepared_tree": {
            "write_methods": dict(sorted(link_methods.items())),
        },
    }


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    normalized_dir = output_dir / "normalized"
    normalized_train_dir = normalized_dir / "train"
    normalized_test_dir = normalized_dir / "test"

    paths = validate_paths(project_root)
    train_rows = read_csv_rows(paths["train_csv"])
    sample_rows = read_csv_rows(paths["sample_submission_csv"])

    train_records, train_extras = build_train_records(
        project_root=project_root,
        train_rows=train_rows,
        train_dir=paths["train_dir"],
        normalized_train_dir=normalized_train_dir,
    )
    test_records, test_extras = build_test_records(
        project_root=project_root,
        sample_rows=sample_rows,
        test_dir=paths["test_dir"],
        normalized_test_dir=normalized_test_dir,
    )

    assign_stratified_folds(train_records, folds=args.folds, seed=args.seed)
    link_methods = materialize_prepared_tree(project_root, train_records, test_records)

    train_fieldnames = [
        "image_name",
        "label",
        "split",
        "fold",
        "source_prefix",
        "actual_format",
        "width",
        "height",
        "has_extension_mismatch",
        "original_path",
        "prepared_path",
    ]
    test_fieldnames = [
        "id",
        "image_name",
        "actual_format",
        "width",
        "height",
        "has_extension_mismatch",
        "original_path",
        "prepared_path",
    ]

    all_train_manifest_path = output_dir / "all_train_manifest.csv"
    train_manifest_path = output_dir / "train_manifest.csv"
    valid_manifest_path = output_dir / "valid_manifest.csv"
    test_manifest_path = output_dir / "test_manifest.csv"
    report_path = output_dir / "dataset_report.json"
    submission_template_path = output_dir / "submission_template.csv"

    train_manifest_rows = [record for record in train_records if str(record["split"]) == "train"]
    valid_manifest_rows = [record for record in train_records if str(record["split"]) == "valid"]

    write_csv(all_train_manifest_path, train_records, train_fieldnames)
    write_csv(train_manifest_path, train_manifest_rows, train_fieldnames)
    write_csv(valid_manifest_path, valid_manifest_rows, train_fieldnames)
    write_csv(test_manifest_path, test_records, test_fieldnames)
    shutil.copy2(paths["sample_submission_csv"], submission_template_path)

    report = summarize_records(
        train_records=train_records,
        test_records=test_records,
        train_extras=train_extras,
        test_extras=test_extras,
        fold_count=args.folds,
        seed=args.seed,
        link_methods=link_methods,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"All-train manifest: {all_train_manifest_path}")
    print(f"Prepared train manifest: {train_manifest_path}")
    print(f"Prepared valid manifest: {valid_manifest_path}")
    print(f"Prepared test manifest: {test_manifest_path}")
    print(f"Dataset report: {report_path}")
    print(f"Submission template: {submission_template_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
