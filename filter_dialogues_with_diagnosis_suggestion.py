from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional


ID_PATTERN = re.compile(r"(?m)^id=(\d+)\s*$")


def split_records(raw: str) -> List[Dict[str, str]]:
    """Split a year file into record blocks by lines like `id=123`."""
    matches = list(ID_PATTERN.finditer(raw))
    records: List[Dict[str, str]] = []

    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        block = raw[start:end].strip()
        records.append({"id": match.group(1), "block": block})

    return records


def extract_between(block: str, start_marker_pattern: str, end_marker_pattern: str) -> str:
    start_match = re.search(start_marker_pattern, block)
    if not start_match:
        return ""

    tail = block[start_match.end() :]
    end_match = re.search(end_marker_pattern, tail)
    content = tail[: end_match.start()] if end_match else tail
    return content.strip()


def parse_record_metadata(block: str) -> Dict[str, str]:
    url_match = re.search(r"https?://\S+", block)
    faculty_match = re.search(r"Doctor faculty\s*\n(.+)", block)

    return {
        "url": url_match.group(0) if url_match else "",
        "doctor_faculty": faculty_match.group(1).strip() if faculty_match else "",
    }


def extract_dialogue(block: str) -> str:
    return extract_between(
        block,
        r"\nDialogue\s*\n",
        r"\n\s*(?:Diagnosis and suggestions|病情摘要及初步印象|疾病诊断)\s*",
    )


def extract_diagnosis_and_prescription(block: str) -> Dict[str, str]:
    # Format A:
    # - 病情摘要及初步印象：...
    # - 总结建议：...
    diagnosis_a = extract_between(
        block,
        r"病情摘要及初步印象\s*[：:]\s*",
        r"\n\s*总结建议\s*[：:]\s*",
    )
    prescription_a = extract_between(
        block,
        r"总结建议\s*[：:]\s*",
        r"\Z",
    )

    # Format B:
    # - 疾病诊断：...
    # - 药品：...
    diagnosis_b = extract_between(
        block,
        r"疾病诊断\s*[：:]\s*",
        r"\n\s*药品\s*[：:]\s*",
    )
    prescription_b = extract_between(
        block,
        r"药品\s*[：:]\s*",
        r"\Z",
    )

    diagnosis = diagnosis_a if diagnosis_a else diagnosis_b
    prescription = prescription_a if prescription_a else prescription_b
    return {"diagnosis": diagnosis, "prescription": prescription}


def filter_records_from_file(year_file: Path, require_both: bool = True) -> List[Dict[str, str]]:
    raw = year_file.read_text(encoding="utf-8", errors="ignore")
    records = split_records(raw)

    filtered: List[Dict[str, str]] = []
    year = year_file.stem

    for record in records:
        block = record["block"]

        parsed = extract_diagnosis_and_prescription(block)
        diagnosis = parsed["diagnosis"]
        prescription = parsed["prescription"]
        dialogue = extract_dialogue(block)

        include = bool(diagnosis) and bool(prescription)
        if not require_both:
            include = bool(diagnosis) or bool(prescription)

        if not include:
            continue

        metadata = parse_record_metadata(block)
        filtered.append(
            {
                "year": year,
                "id": record["id"],
                "faculty": metadata["doctor_faculty"],
                "dialogue": dialogue,
                "diagnosis": diagnosis,
                "prescription": prescription,
            }
        )

    return filtered


def find_year_files(dataset_dir: Path, years: Optional[List[str]]) -> List[Path]:
    if years:
        return [dataset_dir / f"{year}.txt" for year in years]
    return sorted(dataset_dir.glob("*.txt"))


def write_json(records: List[Dict[str, str]], output_file: Path) -> None:
    counts_by_year: Dict[str, int] = {}
    for item in records:
        counts_by_year[item["year"]] = counts_by_year.get(item["year"], 0) + 1

    output_records: List[Dict[str, str]] = []
    for index, item in enumerate(records, start=1):
        output_records.append(
            {
                "id": index,
                "case_id": f"{item['year']}_{item['id']}",
                "faculty": item["faculty"],
                "dialogue": item["dialogue"],
                "diagnosis": item["diagnosis"],
                "prescription": item["prescription"],
            }
        )

    payload = {
        "total_records": len(records),
        "counts_by_year": dict(sorted(counts_by_year.items())),
        "records": output_records,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_txt(records: List[Dict[str, str]], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)

    chunks: List[str] = []
    for index, item in enumerate(records, start=1):
        chunks.append(
            f"id={index} case_id={item['year']}_{item['id']} faculty={item['faculty']}"
        )
        chunks.append("Dialogue")
        chunks.append(item["dialogue"])
        chunks.append("")
        chunks.append("Diagnosis")
        chunks.append(item["diagnosis"])
        chunks.append("")
        chunks.append("Prescription")
        chunks.append(item["prescription"])
        chunks.append("=" * 80)

    output_file.write_text("\n\n".join(chunks), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter medical dialogue records that include diagnosis and suggestion, and merge all years."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("Medical-Dialogue-Dataset-Chinese"),
        help="Directory containing year .txt files.",
    )
    parser.add_argument(
        "--years",
        type=str,
        default="",
        help="Comma-separated years like 2010,2011. Leave empty for all years in dataset-dir.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs") / "diagnosis_suggestion" / "merged_dialogues.json",
        help="Output file path.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "txt"],
        default="json",
        help="Output format. JSON is recommended for later analysis.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Include records if either diagnosis or suggestion is present, instead of requiring both.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    years = [y.strip() for y in args.years.split(",") if y.strip()] if args.years else None
    year_files = find_year_files(args.dataset_dir, years)

    all_records: List[Dict[str, str]] = []
    missing_files: List[str] = []

    for year_file in year_files:
        if not year_file.exists():
            missing_files.append(str(year_file))
            continue
        all_records.extend(filter_records_from_file(year_file, require_both=not args.allow_partial))

    if args.format == "json":
        write_json(all_records, args.output_file)
    else:
        write_txt(all_records, args.output_file)

    print(f"Processed year files: {len(year_files)}")
    print(f"Matched records: {len(all_records)}")
    print(f"Output written to: {args.output_file}")
    if missing_files:
        print("Missing files:")
        for path in missing_files:
            print(f"- {path}")


if __name__ == "__main__":
    main()