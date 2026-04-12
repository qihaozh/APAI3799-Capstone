import argparse
import concurrent.futures
import http.client
import json
import os
import random
import socket
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from urllib import error, request

try:
    import certifi
except ImportError:
    certifi = None

from evaluation_rubric import summarize_records
from persona_library import PersonaLibrary
from prompt_builders import CaseContext, DoctorPromptBuilder, PatientPromptBuilder


def load_dotenv_if_present(dotenv_path: str = ".env") -> None:
    path = Path(dotenv_path)
    if not path.exists() or not path.is_file():
        return

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].strip()
        if "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if len(value) >= 2 and ((value[0] == '"' and value[-1] == '"') or (value[0] == "'" and value[-1] == "'")):
            value = value[1:-1]

        os.environ[key] = value


@dataclass
class SeedCase:
    case_id: str
    disease: str
    description: str
    year: str = ""
    faculty: str = ""
    seed_dialogue: str = ""
    diagnosis: str = ""
    prescription: str = ""

    def to_case_context(self) -> CaseContext:
        return CaseContext(
            case_id=self.case_id,
            disease=self.disease,
            description=self.description,
        )


def parse_cases_from_file(file_path: Path, limit: int) -> List[SeedCase]:
    _ = file_path
    _ = limit
    raise NotImplementedError("parse_cases_from_file is replaced by merged JSON loader")


def _build_case_description(seed_dialogue: str, diagnosis: str, prescription: str) -> str:
    dialogue = (seed_dialogue or "").strip().replace("\r\n", "\n")
    diagnosis_text = (diagnosis or "").strip()
    prescription_text = (prescription or "").strip()

    # Keep prompt context compact while preserving key clues from merged seeds.
    dialogue_snippet = dialogue[:240]
    if len(dialogue) > 240:
        dialogue_snippet += "..."

    return (
        f"种子对话片段：{dialogue_snippet}\n"
        f"历史诊断：{diagnosis_text or '未知'}\n"
        f"历史用药/建议：{prescription_text or '未知'}"
    )


def _parse_sample_id_spec(sample_id: str) -> List[tuple[int, int]]:
    spec = (sample_id or "").strip()
    if not spec:
        return []

    ranges: List[tuple[int, int]] = []
    for token in [x.strip() for x in spec.split(",") if x.strip()]:
        if "-" in token:
            left, right = token.split("-", 1)
            try:
                start = int(left.strip())
                end = int(right.strip())
            except ValueError as exc:
                raise SystemExit(
                    "--sample-id format error. Use forms like '1-100', '200-400', or '15'."
                ) from exc
            if start <= 0 or end <= 0:
                raise SystemExit("--sample-id values must be positive integers.")
            if start > end:
                start, end = end, start
            ranges.append((start, end))
        else:
            try:
                value = int(token)
            except ValueError as exc:
                raise SystemExit(
                    "--sample-id format error. Use forms like '1-100', '200-400', or '15'."
                ) from exc
            if value <= 0:
                raise SystemExit("--sample-id values must be positive integers.")
            ranges.append((value, value))
    return ranges


def _id_in_ranges(value: int, ranges: List[tuple[int, int]]) -> bool:
    if not ranges:
        return True
    return any(start <= value <= end for start, end in ranges)


def load_seed_cases_from_merged_json(
    seed_json_path: Path,
    sample_count: str,
    seed: int,
    sample_id: str = "",
) -> List[SeedCase]:
    if not seed_json_path.exists():
        raise SystemExit(f"Merged JSON not found: {seed_json_path}")

    payload = json.loads(seed_json_path.read_text(encoding="utf-8", errors="ignore"))
    records = payload.get("records", [])
    if not isinstance(records, list):
        raise SystemExit(f"Invalid merged JSON format: {seed_json_path}")

    id_ranges = _parse_sample_id_spec(sample_id)

    cases: List[SeedCase] = []
    for item in records:
        if not isinstance(item, dict):
            continue

        merged_id_raw = str(item.get("id", "")).strip()
        merged_id: int | None = None
        if merged_id_raw:
            try:
                merged_id = int(merged_id_raw)
            except ValueError:
                merged_id = None

        if id_ranges:
            if merged_id is None or not _id_in_ranges(merged_id, id_ranges):
                continue

        dialogue = str(item.get("dialogue", "")).strip()
        diagnosis = str(item.get("diagnosis", "")).strip()
        prescription = str(item.get("prescription", "")).strip()
        if not dialogue:
            continue

        case_id = str(item.get("case_id", "")).strip()
        if not case_id:
            # Backward compatibility with old merged schema.
            year = str(item.get("year", "")).strip()
            record_id = merged_id_raw
            case_id = f"{year}_{record_id}" if year and record_id else record_id or year or "unknown"

        year = ""
        if "_" in case_id:
            prefix = case_id.split("_", 1)[0].strip()
            if prefix.isdigit() and len(prefix) == 4:
                year = prefix

        disease = diagnosis or "未知"
        description = _build_case_description(
            seed_dialogue=dialogue,
            diagnosis=diagnosis,
            prescription=prescription,
        )

        cases.append(
            SeedCase(
                case_id=case_id,
                disease=disease,
                description=description,
                year=year,
                faculty=str(item.get("faculty", "")).strip(),
                seed_dialogue=dialogue,
                diagnosis=diagnosis,
                prescription=prescription,
            )
        )

    if not cases:
        sample_id_tip = f" (sample-id={sample_id})" if sample_id.strip() else ""
        raise SystemExit(f"No valid seed cases found in merged JSON: {seed_json_path}{sample_id_tip}")

    rng = random.Random(seed)
    rng.shuffle(cases)

    normalized = sample_count.strip().lower()
    if normalized == "all":
        return cases

    try:
        n = int(normalized)
    except ValueError as exc:
        raise SystemExit("--sample-count must be an integer (e.g. 5/10) or 'all'.") from exc

    if n <= 0:
        raise SystemExit("--sample-count must be > 0 or 'all'.")

    return cases[: min(n, len(cases))]


def _build_gemini_url(api_base_url: str, model: str, api_key: str) -> str:
    endpoint = api_base_url.strip().rstrip("/")
    if "a.loping151.net" in endpoint:
        return f"{endpoint}/chat/completions"
    if endpoint.endswith("/v1beta") or endpoint.endswith("/v1"):
        return f"{endpoint}/models/{model}:generateContent?key={api_key}"
    if "generativelanguage.googleapis.com" in endpoint:
        return f"{endpoint}/v1beta/models/{model}:generateContent?key={api_key}"
    return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"


def _map_messages_to_gemini(messages: List[Dict[str, str]], is_openai: bool = False, model: str = "") -> Dict[str, object]:
    if is_openai:
        # Map to OpenAI format
        mapped_messages = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if not content:
                continue
            # Some models don't like system messages, but typically OpenAI does
            mapped_role = "assistant" if role == "model" else role
            mapped_messages.append({"role": mapped_role, "content": content})
        return {"model": model, "messages": mapped_messages}

    # Default Gemini Format
    system_chunks = [m.get("content", "") for m in messages if m.get("role") == "system" and m.get("content")]
    system_instruction = "\n\n".join(system_chunks).strip()

    contents: List[Dict[str, object]] = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if not content or role == "system":
            continue
        gemini_role = "user" if role == "user" else "model"
        contents.append({"role": gemini_role, "parts": [{"text": content}]})

    payload: Dict[str, object] = {"contents": contents}
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    return payload


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def call_gemini_api(
    api_base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
) -> str:
    url = _build_gemini_url(api_base_url=api_base_url, model=model, api_key=api_key)
    safe_url = url.split("?key=", 1)[0]
    
    is_openai_compat = "a.loping151.net" in api_base_url
    payload = _map_messages_to_gemini(messages, is_openai=is_openai_compat, model=model)
    data = json.dumps(payload).encode("utf-8")
    ssl_context = _build_ssl_context()

    attempts = max_retries + 1
    last_error: Exception | None = None

    for attempt in range(attempts):
        req = request.Request(url=url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if is_openai_compat:
            req.add_header("Authorization", f"Bearer {api_key}")
        req.add_header("Connection", "close")

        try:
            with request.urlopen(req, timeout=timeout_seconds, context=ssl_context) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if "error" in body:
                    msg = str(body.get("error", {}).get("message", body.get("error")))
                    raise RuntimeError(f"API response error: {msg}")
                
                if is_openai_compat:
                    choices = body.get("choices", [])
                    if not choices:
                        raise RuntimeError(f"API response missing choices: {body}")
                    text = choices[0].get("message", {}).get("content", "").strip()
                else:
                    candidates = body.get("candidates", [])
                    if not candidates:
                        raise RuntimeError(f"API response missing candidates: {body}")

                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join([p.get("text", "") for p in parts if isinstance(p, dict)]).strip()
                
                if not text:
                    raise RuntimeError(f"API response has empty text: {body}")
                return text
        except error.HTTPError as exc:
            message = exc.read().decode("utf-8", errors="ignore")
            retryable = exc.code in (408, 409, 429, 500, 502, 503, 504)
            last_error = RuntimeError(
                f"Gemini HTTPError {exc.code} (model={model}, url={safe_url}): {message}"
            )
            if not retryable or attempt >= attempts - 1:
                raise last_error from exc
        except (
            error.URLError,
            TimeoutError,
            socket.timeout,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            ssl.SSLError,
        ) as exc:
            last_error = RuntimeError(
                f"Gemini network timeout/error (model={model}, url={safe_url}, attempt={attempt + 1}/{attempts}): {exc}"
            )
            if attempt >= attempts - 1:
                raise last_error from exc

        # Add jitter and cap sleep to avoid synchronized retries during transient outages.
        backoff_seconds = min(30.0, retry_backoff_seconds * (2 ** attempt))
        jitter_seconds = random.uniform(0.0, 0.75)
        time.sleep(backoff_seconds + jitter_seconds)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Gemini API call failed for unknown reason")


def simulate_one_dialogue(
    api_base_url: str,
    api_key: str,
    patient_model: str,
    doctor_model: str,
    persona_name: str,
    case: SeedCase,
    rounds: int,
    patient_temperature: float,
    doctor_temperature: float,
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
    sleep_ms: int,
) -> Dict:
    _ = patient_temperature
    _ = doctor_temperature

    def _extract_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```json"):
            text = text[len("```json"):]
        elif text.startswith("```"):
            text = text[len("```"):]
        if text.endswith("```"):
            text = text[:-3]
        try:
            return json.loads(text.strip())
        except Exception:
            return {"utterance": text, "parse_error": True, "raw": text}

    case_context = case.to_case_context()

    patient_messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": PatientPromptBuilder.build(
                persona_instruction=PersonaLibrary.get_prompt(persona_name),
                case=case_context,
            ),
        }
    ]
    doctor_messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": DoctorPromptBuilder.build_system(case_context),
        }
    ]

    turns: List[Dict[str, object]] = []
    for turn_idx in range(rounds):
        doctor_messages.append(
            {
                "role": "user",
                "content": DoctorPromptBuilder.build_user(turn_idx, turns, case_context),
            }
        )
        doctor_text = call_gemini_api(
            api_base_url=api_base_url,
            api_key=api_key,
            model=doctor_model,
            messages=doctor_messages,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
        doctor_parsed = _extract_json(doctor_text)
        doctor_utterance = doctor_parsed.get("utterance", doctor_text)
        doctor_messages.append({"role": "assistant", "content": doctor_text})

        patient_messages.append({"role": "user", "content": f"医生：{doctor_utterance}"})
        patient_text = call_gemini_api(
            api_base_url=api_base_url,
            api_key=api_key,
            model=patient_model,
            messages=patient_messages,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
        patient_parsed = _extract_json(patient_text)
        patient_utterance = patient_parsed.get("utterance", patient_text)
        patient_messages.append({"role": "assistant", "content": patient_text})
        doctor_messages.append({"role": "user", "content": f"病人：{patient_utterance}"})

        turns.append(
            {
                "round": turn_idx + 1,
                "doctor_utterance": doctor_utterance,
                "patient_utterance": patient_utterance,
                "doctor_acts": doctor_parsed.get("dialogue_acts", []),
                "patient_acts": patient_parsed.get("dialogue_acts", []),
                "patient_state": patient_parsed.get("patient_state", {})
            }
        )
        if sleep_ms > 0:
            time.sleep(sleep_ms / 1000.0)

    return {
        "persona": persona_name,
        "persona_display_name": PersonaLibrary.get(persona_name).display_name,
        "case_id": case.case_id,
        "year": case.year,
        "faculty": case.faculty,
        "disease": case.disease,
        "seed_description": case.description,
        "seed_diagnosis": case.diagnosis,
        "seed_prescription": case.prescription,
        "turn_count": len(turns),
        "turns": turns,
    }


def group_records_by_persona(records: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for record in records:
        persona = record.get("persona", "unknown")
        grouped.setdefault(persona, []).append(record)
    return grouped


def group_failures_by_persona(failures: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for item in failures:
        persona = item.get("persona", "unknown")
        grouped.setdefault(persona, []).append(item)
    return grouped


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_aggregate_outputs(out_dir: Path, records: List[Dict], failures: List[Dict]) -> None:
    aggregate_dir = out_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_records(records)
    summary["failed_dialogues"] = failures

    save_json(aggregate_dir / "dialogues.json", records)
    save_json(aggregate_dir / "summary.json", summary)
    save_json(aggregate_dir / "failures.json", failures)

    print(f"Saved aggregate dialogues to: {aggregate_dir / 'dialogues.json'}")
    print(f"Saved aggregate summary to: {aggregate_dir / 'summary.json'}")
    print(f"Saved aggregate failures to: {aggregate_dir / 'failures.json'}")


def save_persona_split_outputs(out_dir: Path, records: List[Dict], failures: List[Dict]) -> None:
    records_by_persona = group_records_by_persona(records)
    failures_by_persona = group_failures_by_persona(failures)

    all_personas = sorted(set(records_by_persona.keys()) | set(failures_by_persona.keys()))

    for persona_name in all_personas:
        persona_dir = out_dir / persona_name
        persona_dir.mkdir(parents=True, exist_ok=True)

        persona_records = records_by_persona.get(persona_name, [])
        persona_failures = failures_by_persona.get(persona_name, [])
        persona_summary = summarize_records(persona_records)
        persona_summary["failed_dialogues"] = persona_failures
        persona_summary["persona_display_name"] = (
            PersonaLibrary.get(persona_name).display_name if PersonaLibrary.exists(persona_name) else persona_name
        )

        save_json(persona_dir / "dialogues.json", persona_records)
        save_json(persona_dir / "summary.json", persona_summary)
        save_json(persona_dir / "failures.json", persona_failures)

        print(f"Saved persona dialogues to: {persona_dir / 'dialogues.json'}")
        print(f"Saved persona summary to: {persona_dir / 'summary.json'}")
        print(f"Saved persona failures to: {persona_dir / 'failures.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Objective 1: persona injection dialogue simulation")
    parser.add_argument(
        "--seed-json",
        default="outputs/diagnosis_suggestion/merged_dialogues.json",
        help="Path to merged seed file generated by filter_dialogues_with_diagnosis_suggestion.py",
    )
    parser.add_argument(
        "--sample-count",
        default="all",
        help="Number of seed dialogues to simulate: 5, 10, or all.",
    )
    parser.add_argument(
        "--sample-id",
        default="",
        help="Filter seed records by merged id. Examples: 1-100, 200-400, 15, or 1-100,200-400.",
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--personas",
        default=",".join(PersonaLibrary.names()),
        help="Comma-separated persona names to run, e.g. articulate_structured or articulate_structured,limited_knowledge_plain",
    )

    parser.add_argument("--model", default=os.getenv("PATIENT_SIM_MODEL", "gemini-3-flash-preview"))
    parser.add_argument("--doctor-model", default=os.getenv("PATIENT_SIM_DOCTOR_MODEL", ""))
    parser.add_argument(
        "--api-base-url",
        default=os.getenv("PATIENT_SIM_API_BASE_URL")
        or os.getenv("PATIENT_SIM_API_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    parser.add_argument("--api-key", default=os.getenv("PATIENT_SIM_API_KEY", ""))

    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--doctor-temperature", type=float, default=0.4)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-backoff-seconds", type=float, default=1.5)
    parser.add_argument("--dialogue-max-retries", type=int, default=2)
    parser.set_defaults(continue_on_error=True)
    parser.add_argument(
        "--continue-on-error",
        dest="continue_on_error",
        action="store_true",
        help="Skip failed dialogues and continue (default).",
    )
    parser.add_argument(
        "--fail-fast",
        dest="continue_on_error",
        action="store_false",
        help="Stop the run on first failed dialogue.",
    )
    parser.add_argument("--sleep-ms", type=int, default=100)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=int(os.getenv("PATIENT_SIM_MAX_WORKERS", "4")),
        help="Maximum concurrent dialogues to generate. Set 1 for sequential mode.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/objective1")
    return parser.parse_args()


def _run_dialogue_with_retries(
    api_base_url: str,
    api_key: str,
    patient_model: str,
    doctor_model: str,
    persona_name: str,
    case: SeedCase,
    rounds: int,
    patient_temperature: float,
    doctor_temperature: float,
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
    sleep_ms: int,
    dialogue_max_retries: int,
) -> Dict[str, object]:
    dialogue_attempts = max(1, dialogue_max_retries + 1)
    last_exc: Exception | None = None

    for attempt_idx in range(dialogue_attempts):
        try:
            record = simulate_one_dialogue(
                api_base_url=api_base_url,
                api_key=api_key,
                patient_model=patient_model,
                doctor_model=doctor_model,
                persona_name=persona_name,
                case=case,
                rounds=rounds,
                patient_temperature=patient_temperature,
                doctor_temperature=doctor_temperature,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
                sleep_ms=sleep_ms,
            )
            return {"ok": True, "record": record}
        except Exception as exc:
            last_exc = exc
            if attempt_idx < dialogue_attempts - 1:
                print(
                    f"[retry-dialogue] persona={persona_name} case={case.case_id} "
                    f"attempt={attempt_idx + 1}/{dialogue_attempts} reason={exc}"
                )
                time.sleep(min(8.0, retry_backoff_seconds * (2 ** attempt_idx)))

    error_message = str(last_exc) if last_exc is not None else "Unknown dialogue generation error"
    return {
        "ok": False,
        "failure": {"persona": persona_name, "case_id": case.case_id, "error": error_message},
    }


def main() -> None:
    load_dotenv_if_present()
    args = parse_args()

    if not args.api_key:
        raise SystemExit("Missing API key. Set --api-key or PATIENT_SIM_API_KEY.")

    selected_personas = [x.strip() for x in args.personas.split(",") if x.strip()]
    invalid_personas = PersonaLibrary.validate_names(selected_personas)
    if invalid_personas:
        raise SystemExit(
            f"Invalid persona(s): {invalid_personas}. Available: {sorted(PersonaLibrary.names())}"
        )
    if not selected_personas:
        raise SystemExit("No personas selected. Use --personas with at least one persona name.")
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be a positive integer.")

    seed_json_path = Path(args.seed_json)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doctor_model = args.doctor_model.strip() or args.model
    cases = load_seed_cases_from_merged_json(
        seed_json_path=seed_json_path,
        sample_count=args.sample_count,
        seed=args.seed,
        sample_id=args.sample_id,
    )
    if not cases:
        raise SystemExit("No seed cases loaded. Check merged JSON path/content.")

    records: List[Dict] = []
    failures: List[Dict] = []

    tasks = [(persona_name, case) for persona_name in selected_personas for case in cases]
    total_dialogues = len(tasks)
    if total_dialogues == 0:
        raise SystemExit("No dialogue tasks generated. Check --personas and seed data.")

    max_workers = min(args.max_workers, total_dialogues)
    print(f"Running {total_dialogues} dialogues with max_workers={max_workers}...")

    fail_fast_error: str | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(
                _run_dialogue_with_retries,
                args.api_base_url,
                args.api_key,
                args.model,
                doctor_model,
                persona_name,
                case,
                args.rounds,
                args.temperature,
                args.doctor_temperature,
                args.timeout_seconds,
                args.max_retries,
                args.retry_backoff_seconds,
                args.sleep_ms,
                args.dialogue_max_retries,
            ): (persona_name, case)
            for persona_name, case in tasks
        }

        for future in concurrent.futures.as_completed(future_to_task):
            persona_name, case = future_to_task[future]
            result = future.result()

            if result.get("ok"):
                record = result.get("record")
                if isinstance(record, dict):
                    records.append(record)
                    print(f"[ok] persona={persona_name} case={case.case_id} turns={record.get('turn_count', 0)}")
                else:
                    # Defensive fallback if worker returns malformed success payload.
                    message = "Worker returned invalid success payload"
                    print(f"[error] persona={persona_name} case={case.case_id} reason={message}")
                    failures.append({"persona": persona_name, "case_id": case.case_id, "error": message})
            else:
                failure = result.get("failure")
                if not isinstance(failure, dict):
                    failure = {
                        "persona": persona_name,
                        "case_id": case.case_id,
                        "error": "Unknown failure payload",
                    }
                print(
                    f"[error] persona={failure.get('persona', persona_name)} "
                    f"case={failure.get('case_id', case.case_id)} reason={failure.get('error', 'unknown') }"
                )
                failures.append(failure)

                if not args.continue_on_error:
                    fail_fast_error = str(failure.get("error", "unknown error"))
                    for pending_future in future_to_task:
                        pending_future.cancel()
                    break

    if fail_fast_error is not None:
        raise RuntimeError(
            f"{fail_fast_error}\nTip: transient network errors are common. "
            "Rerun without --fail-fast (default) to continue remaining cases."
        )

    save_aggregate_outputs(out_dir=out_dir, records=records, failures=failures)
    save_persona_split_outputs(out_dir=out_dir, records=records, failures=failures)


if __name__ == "__main__":
    main()
