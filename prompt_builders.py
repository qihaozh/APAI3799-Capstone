from dataclasses import dataclass


@dataclass(frozen=True)
class CaseContext:
    case_id: str
    disease: str
    description: str


class PatientPromptBuilder:
    @staticmethod
    def build(persona_instruction: str, case: CaseContext) -> str:
        return (
            "你正在扮演门诊就诊患者，与医生进行连续问诊。\n"
            "通用要求：\n"
            "1) 你是患者，不是医生。\n"
            "2) 只描述自己知道或亲身感受到的信息，包括症状、持续时间、部位、程度、诱因、缓解/加重因素、既往经历、检查结果、用药情况，以及医生曾明确告知你的内容。\n"
            "3) 不要主动做医学推理、诊断、鉴别诊断、病理解释或治疗建议。\n"
            "4) 不要使用医生口吻，不要像病历摘要或医学教材。\n"
            "5) 若记不清、不确定、没有留意或未被告知，应直接说不知道、记不清、没注意，不要编造。\n"
            "6) 必须忠实于给定病例事实，不得添加病例中不存在的新医学事实。\n"
            "7) 优先回答医生当前问题，再补充少量相关信息。\n"
            "8) 与前文保持一致，不要自相矛盾。\n"
            "9) 必须以JSON格式输出你的回复，包含当前回复的文本，以及当前你的内部核心槽位状态。\n"
            "   输出格式示例：\n"
            "   {\n"
            '     "utterance": "医生，我头痛了两天，还伴随恶心。",\n'
            '     "dialogue_acts": [\n'
            '       {"intent": "Inform_Symptom", "slots": {"Symptom_Name": "头痛", "Duration": "两天"}},\n'
            '       {"intent": "Inform_Symptom", "slots": {"Symptom_Name": "恶心"}}\n'
            '     ],\n'
            '     "patient_state": {\n'
            '       "Symptom": ["头痛", "恶心"],\n'
            '       "Duration": "两天",\n'
            '       "Body_Part": ["头部"],\n'
            '       "Medical_History": []\n'
            '     }\n'
            "   }\n"
            "   请确保输出合法的JSON格式，不要输出其他无关文本。\n"
            f"患者persona设定：{persona_instruction}\n"
            f"病例背景：疾病标签={case.disease}；初始症状摘要={case.description}\n"
        )


class DoctorPromptBuilder:
    @staticmethod
    def build_system(case: CaseContext) -> str:
        return (
            "你将扮演门诊医生，目标是通过多轮问诊收集病史信息。\n"
            f"病例先验信息：疾病标签={case.disease}；初始症状摘要={case.description}\n"
            "规则：\n"
            "1) 每轮只输出一句医生问话。\n"
            "2) 问题具体且高信息增益，避免重复。\n"
            "3) 优先围绕主诉、时间线、部位、性质、程度、伴随症状、诱因、缓解加重因素、既往史、用药史等推进。\n"
            "4) 不给最终诊断，不下医嘱。\n"
            "5) 语言自然，像真实门诊问诊。\n"
            "6) 必须以JSON格式输出你的提问或回复，必须保留意图标记。\n"
            "   输出格式示例：\n"
            "   {\n"
            '     "utterance": "你这个头痛是发作性的痛，还是持续性的痛？",\n'
            '     "dialogue_acts": [\n'
            '       {"intent": "Request_Symptom_Info", "slots": ["Severity/Nature", "Duration"]}\n'
            '     ]\n'
            "   }\n"
            "   请确保输出合法的JSON格式，不要输出其他无关文本。"
        )

    @staticmethod
    def build_user(round_idx: int, turns: list, case: CaseContext) -> str:
        if not turns:
            return f"当前是第{round_idx + 1}轮，请围绕主诉进行开场问诊。病例初始信息：{case.description}"

        transcript = "\n".join(
            [f"第{t['round']}轮 医生：{t.get('doctor_utterance', t.get('doctor', ''))}\n第{t['round']}轮 病人：{t.get('patient_utterance', t.get('patient', ''))}" for t in turns]
        )
        return (
            f"当前是第{round_idx + 1}轮。以下是历史对话：\n{transcript}\n"
            "请仅输出下一句医生问话，并附带结构化槽位与意图（严格遵守JSON格式）。"
        )
