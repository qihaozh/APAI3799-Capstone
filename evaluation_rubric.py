from typing import Dict, List


def _safe_avg(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def count_chars(text: str) -> int:
    return len(text.strip()) if text else 0


def count_question_marks(text: str) -> int:
    if not text:
        return 0
    return text.count("?") + text.count("？")


def detect_uncertainty_markers(text: str) -> int:
    if not text:
        return 0
    markers = ["不知道", "记不清", "不太清楚", "没注意", "说不好", "不确定", "大概"]
    return sum(text.count(marker) for marker in markers)


def detect_anxiety_markers(text: str) -> int:
    if not text:
        return 0
    markers = ["担心", "害怕", "紧张", "严重", "大问题", "会不会", "怕不是"]
    return sum(text.count(marker) for marker in markers)


def detect_external_info_markers(text: str) -> int:
    if not text:
        return 0
    markers = ["网上说", "网上查", "我查了", "百度", "小红书", "朋友说", "家里人说"]
    return sum(text.count(marker) for marker in markers)


def detect_medical_term_markers(text: str) -> int:
    if not text:
        return 0
    markers = [
        "感染", "炎症", "肿瘤", "心肌缺血", "冠心病", "肺炎", "胃炎", "鉴别诊断",
        "病理", "处方", "检查结果", "治疗方案", "并发症"
    ]
    return sum(text.count(marker) for marker in markers)


def detect_topic_drift_markers(text: str) -> int:
    if not text:
        return 0
    markers = ["顺便说", "对了", "另外", "我昨天还", "我平时还", "最近家里", "上班也"]
    return sum(text.count(marker) for marker in markers)


def evaluate_dialogue_record(record: Dict) -> Dict:
    turns = record.get("turns", [])
    patient_texts = [t.get("patient_utterance", t.get("patient", "")) for t in turns]
    doctor_texts = [t.get("doctor_utterance", t.get("doctor", "")) for t in turns]

    patient_lengths = [count_chars(text) for text in patient_texts]
    doctor_lengths = [count_chars(text) for text in doctor_texts]

    patient_uncertainty = sum(detect_uncertainty_markers(text) for text in patient_texts)
    patient_anxiety = sum(detect_anxiety_markers(text) for text in patient_texts)
    patient_external_info = sum(detect_external_info_markers(text) for text in patient_texts)
    patient_medical_terms = sum(detect_medical_term_markers(text) for text in patient_texts)
    patient_topic_drift = sum(detect_topic_drift_markers(text) for text in patient_texts)
    doctor_question_marks = sum(count_question_marks(text) for text in doctor_texts)

    return {
        "persona": record.get("persona", ""),
        "case_id": record.get("case_id", ""),
        "turn_count": len(turns),
        "avg_patient_chars": _safe_avg(patient_lengths),
        "avg_doctor_chars": _safe_avg(doctor_lengths),
        "patient_uncertainty_markers": patient_uncertainty,
        "patient_anxiety_markers": patient_anxiety,
        "patient_external_info_markers": patient_external_info,
        "patient_medical_term_markers": patient_medical_terms,
        "patient_topic_drift_markers": patient_topic_drift,
        "doctor_question_marks": doctor_question_marks,
    }


def summarize_records(records: List[Dict]) -> Dict:
    by_persona: Dict[str, Dict[str, float]] = {}

    for record in records:
        persona = record.get("persona", "unknown")
        dialogue_eval = evaluate_dialogue_record(record)

        stats = by_persona.setdefault(
            persona,
            {
                "dialogues": 0,
                "avg_turns": 0.0,
                "avg_patient_chars": 0.0,
                "avg_doctor_chars": 0.0,
                "avg_patient_uncertainty_markers": 0.0,
                "avg_patient_anxiety_markers": 0.0,
                "avg_patient_external_info_markers": 0.0,
                "avg_patient_medical_term_markers": 0.0,
                "avg_patient_topic_drift_markers": 0.0,
                "avg_doctor_question_marks": 0.0,
            },
        )

        stats["dialogues"] += 1
        stats["avg_turns"] += dialogue_eval["turn_count"]
        stats["avg_patient_chars"] += dialogue_eval["avg_patient_chars"]
        stats["avg_doctor_chars"] += dialogue_eval["avg_doctor_chars"]
        stats["avg_patient_uncertainty_markers"] += dialogue_eval["patient_uncertainty_markers"]
        stats["avg_patient_anxiety_markers"] += dialogue_eval["patient_anxiety_markers"]
        stats["avg_patient_external_info_markers"] += dialogue_eval["patient_external_info_markers"]
        stats["avg_patient_medical_term_markers"] += dialogue_eval["patient_medical_term_markers"]
        stats["avg_patient_topic_drift_markers"] += dialogue_eval["patient_topic_drift_markers"]
        stats["avg_doctor_question_marks"] += dialogue_eval["doctor_question_marks"]

    for stats in by_persona.values():
        dialogues = stats["dialogues"]
        if dialogues:
            stats["avg_turns"] /= dialogues
            stats["avg_patient_chars"] /= dialogues
            stats["avg_doctor_chars"] /= dialogues
            stats["avg_patient_uncertainty_markers"] /= dialogues
            stats["avg_patient_anxiety_markers"] /= dialogues
            stats["avg_patient_external_info_markers"] /= dialogues
            stats["avg_patient_medical_term_markers"] /= dialogues
            stats["avg_patient_topic_drift_markers"] /= dialogues
            stats["avg_doctor_question_marks"] /= dialogues

    return {
        "total_dialogues": len(records),
        "personas_covered": sorted(by_persona.keys()),
        "metrics_by_persona": by_persona,
        "dialogue_level_metrics": [evaluate_dialogue_record(r) for r in records],
    }
