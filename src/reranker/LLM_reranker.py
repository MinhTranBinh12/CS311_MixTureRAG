import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROMPT_DIR

port_map = {
    "llama-3.1-8B": 6666,
    "Mistral-Nemo": 6667,
    "Phi-3.5-mini": 6668,
    "Qwen2.5-7B": 6669,
    "Qwen2.5-72B": 6670,
    "Qwen2.5-32B": 6671,
    "Gemma-2-9b-it": 6672,
    "Yi-1.5-9B": 6673,
}


def get_llm_response(model: str, prompt: str, temperature: float = 0) -> str:
    port = port_map[model]
    url = f"http://localhost:{port}/generate"
    response = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        data=json.dumps({"prompt": prompt, "temperature": temperature}),
        timeout=120,
    )
    if response.status_code == 200:
        return response.json().get("response", "")
    return f"Error: {response.status_code}, {response.text}"


def _parse_uid_list(raw_answer: str, candidate_uids: List[str]) -> List[str]:
    """Extract ranked document UID list from LLM output, safely falling back to top-1 candidate."""
    cleaned = (raw_answer or "").strip()
    cleaned = re.sub(r"^```(?:json|python)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    snippet = cleaned[start : end + 1] if (start != -1 and end > start) else cleaned

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(snippet)
            if isinstance(parsed, list):
                valid = [str(u).strip() for u in parsed if str(u).strip() in candidate_uids]
                if valid:
                    return valid
                non_empty = [str(u).strip() for u in parsed if str(u).strip()]
                if non_empty:
                    return non_empty
        except Exception:
            pass

    # Fallback: check if any candidate UID appears literally in the LLM text
    matched = [uid for uid in candidate_uids if uid in cleaned]
    if matched:
        return [matched[0]]
    return candidate_uids[:1]


class LLM_reranker:
    def __init__(
        self,
        output_list2: Optional[List[Dict[str, Any]]] = None,
        model_LLM_reranker: str = "gemini-2.5-flash",
        qa_dataset: Optional[List[Dict[str, Any]]] = None,
        total_question_num: int = 0,
        client=None,
        use_local_http: bool = False,
    ):
        self.output_list2 = output_list2 or []
        self.model_LLM_reranker = model_LLM_reranker
        self.qa_dataset = qa_dataset or []
        self.total_question_num = total_question_num or len(self.qa_dataset)
        self.client = client
        self.use_local_http = use_local_http
        self._prompt_template = (PROMPT_DIR / "LLM_rerank_to_top1.md").read_text(encoding="utf-8")

    def rerank_single(self, question: str, related_docs: List[Dict[str, Any]]) -> List[str]:
        """Select the most relevant document UID(s) for a single question."""
        candidate_uids = [d["document_uid"] for d in related_docs if d.get("related_doc_detail")]
        if not candidate_uids:
            return [d["document_uid"] for d in related_docs[:1]]
        if len(candidate_uids) == 1:
            return candidate_uids

        prompt_parts = [self._prompt_template.replace("{{question}}", question), ""]
        for doc in related_docs:
            details = doc.get("related_doc_detail") or []
            if details:
                uid = doc["document_uid"]
                doc_content = " ".join(details)
                prompt_parts.append(f"Document UID: {uid}\nContent: {doc_content}\n")
        prompt_top1 = "\n".join(prompt_parts)

        if self.use_local_http and self.model_LLM_reranker in port_map:
            answer = get_llm_response(self.model_LLM_reranker, prompt_top1).strip()
        else:
            retries = 5
            delay = 3.0
            answer = ""
            for attempt in range(retries):
                try:
                    response = self.client.chat.completions.create(
                        model=self.model_LLM_reranker,
                        temperature=0,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a professional financial document analyst. "
                                    "Identify the single most relevant document UID and output ONLY a JSON list like [\"UID\"]."
                                ),
                            },
                            {"role": "user", "content": prompt_top1},
                        ],
                    )
                    answer = (response.choices[0].message.content or "").strip()
                    break
                except Exception as exc:
                    err_low = str(exc).lower()
                    if "tokens per day" in err_low or "requests per day" in err_low:
                        raise RuntimeError(f"Daily quota reached during reranking: {exc}") from exc
                    if attempt < retries - 1:
                        time.sleep(delay)
                        delay = min(delay * 2, 30.0)
                    else:
                        print(f"[LLM_reranker] Falling back to top-1 candidate due to error: {exc}")
                        return candidate_uids[:1]

        return _parse_uid_list(answer, candidate_uids)

    def run_llm_rerank(
        self,
        checkpoint_path: Optional[str] = None,
        resume: bool = False,
    ) -> List[Dict[str, Any]]:
        done_map: Dict[str, Dict[str, Any]] = {}
        if resume and checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for row in json.load(f):
                    done_map[row["question"]] = row

        qa_input = []
        for entry in tqdm(self.output_list2, desc="Stage 2: LLM Reranking"):
            question = entry["question"]
            if question in done_map:
                qa_input.append(done_map[question])
                continue
            related_docs = entry["related_doc"]
            related_top1 = self.rerank_single(question, related_docs)
            row = {"question": question, "related_top1": related_top1}
            qa_input.append(row)
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(qa_input, f, indent=4, ensure_ascii=False)
        return qa_input

    def hit_rate_evaluate(self, qa_input: List[Dict[str, Any]]) -> float:
        if not qa_input or not self.qa_dataset:
            return 0.0
        count_top1 = 0
        for idx, entry in enumerate(qa_input):
            if idx < len(self.qa_dataset) and self.qa_dataset[idx]["document_uid"] in entry["related_top1"]:
                count_top1 += 1
        denom = self.total_question_num or len(qa_input)
        hit_rate_top1 = count_top1 / denom
        print(f"Top 1 Hit Rate: {count_top1}/{denom} = {hit_rate_top1:.5f}")
        return hit_rate_top1
