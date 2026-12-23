import ast
import json
import operator
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    """Call local LLM via HTTP interface."""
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


class QA_module:
    def __init__(
        self,
        dev_doc_path: Optional[str] = None,
        dev_qa_path: Optional[str] = None,
        use_calculator: bool = True,
        model_RECAP_qa: str = "openai/gpt-oss-120b",
        client=None,
        prompt_file: str = "qa_RECAP.md",
        use_local_http: bool = False,
    ):
        """Initialize RECAP QA module with document/QA paths, model info, and OpenAI-compatible client."""
        self.dev_doc_path = dev_doc_path
        self.dev_qa_path = dev_qa_path
        self.client = client
        self.model_RECAP_qa = model_RECAP_qa
        self.use_calculator = use_calculator
        self.use_local_http = use_local_http
        self.prompt_path = PROMPT_DIR / prompt_file

    def call_oneshot_RECAP_prompt(
        self,
        information1: Any,
        information2: Any,
        question: str,
        model_RECAP_qa: Optional[str] = None,
        memory_context: str = "",
    ) -> Tuple[str, str, Any, str]:
        """Call LLM with RECAP prompt and parse <answer> + ##formula## + AST safe_eval result."""
        active_model = model_RECAP_qa or self.model_RECAP_qa
        prompt_template = self.prompt_path.read_text(encoding="utf-8")

        text_str = "\n".join(information1) if isinstance(information1, list) else str(information1)
        table_str = "\n\n".join(information2) if isinstance(information2, list) else str(information2)
        oneshot_prompt = (
            prompt_template
            .replace("{{info1}}", text_str)
            .replace("{{info2}}", table_str)
            .replace("{{info3}}", str(question))
        )

        if self.use_local_http and active_model in port_map:
            full_answer = get_llm_response(active_model, oneshot_prompt).strip()
        else:
            retries = 5
            delay = 4.0
            full_answer = ""
            sys_prompt = "You are a precise financial document analyst following the 5-step RECAP protocol."
            if memory_context:
                sys_prompt += (
                    "\n\nRelevant agent memory & user preferences (follow user formatting/language preferences "
                    "in your explanation while ALWAYS keeping `<final_answer>` and `##formula##` markers exact):\n"
                    f"{memory_context}"
                )
            for attempt in range(retries):
                try:
                    response = self.client.chat.completions.create(
                        model=active_model,
                        temperature=0,
                        messages=[
                            {
                                "role": "system",
                                "content": sys_prompt,
                            },
                            {"role": "user", "content": oneshot_prompt},
                        ],
                    )
                    full_answer = (response.choices[0].message.content or "").strip()
                    break
                except Exception as exc:
                    err_low = str(exc).lower()
                    if "tokens per day" in err_low or "requests per day" in err_low:
                        raise RuntimeError(f"Daily quota reached during QA: {exc}") from exc
                    if attempt < retries - 1:
                        m_sec = re.search(r"try again in\s+([\d.]+)s", err_low)
                        sleep_s = (float(m_sec.group(1)) + 1.5) if m_sec else delay
                        time.sleep(min(sleep_s, 65.0))
                        delay = min(delay * 2, 30.0)
                    else:
                        raise RuntimeError(f"QA LLM call failed after {retries} attempts: {exc}")

        matches1 = re.findall(r"<(.*?)>", full_answer)
        matches2 = re.findall(r"##(.*?)##", full_answer)
        direct_ans = matches1[-1].strip() if matches1 else ""
        raw_formula = matches2[-1].strip() if matches2 else ""

        formula_cal_res: Any = ""
        if raw_formula and raw_formula.lower() not in ("none", "n/a", "null", ""):
            result = self.safe_eval(raw_formula)
            if isinstance(result, (int, float)):
                formula_cal_res = round(result, 5)

        return full_answer, direct_ans, formula_cal_res, raw_formula

    def safe_eval(self, expr: str):
        """
        Safely evaluate a mathematical expression string using Python's AST (no raw eval).
        Supports +, -, *, /, **, unary +/- and numeric literals only.
        """
        allowed_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

        def eval_node(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
                left = eval_node(node.left)
                right = eval_node(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("Exponent too large")
                return allowed_operators[type(node.op)](left, right)
            if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
                return allowed_operators[type(node.op)](eval_node(node.operand))
            raise TypeError(f"Unsupported expression node: {type(node)}")

        try:
            cleaned = expr.strip().replace(",", "")
            tree = ast.parse(cleaned, mode="eval").body
            return eval_node(tree)
        except Exception as exc:
            print(f"[safe_eval] Could not evaluate '{expr}': {exc}")
            return ""

    @staticmethod
    def find_document_by_uid(documents: List[Dict[str, Any]], uid: str) -> Optional[Dict[str, Any]]:
        for doc in documents:
            if doc.get("uid") == uid:
                return doc
        return None

    def answer_single(
        self,
        question: str,
        document: Optional[Dict[str, Any]],
        model_RECAP_qa: Optional[str] = None,
        memory_context: str = "",
    ) -> Dict[str, Any]:
        """Interactive single-question RECAP QA with external calculator verification."""
        if document is None:
            return {
                "question": question,
                "document_uid": "",
                "direct_answer": "No matching document found.",
                "formula": "",
                "formula_ans": "",
                "final_answer": "No matching document found.",
                "used_calculator": False,
                "full_reasoning": "",
            }

        paragraphs = document.get("paragraphs", [])
        tables = document.get("tables", [])
        full_reasoning, direct_ans, formula_ans, formula = self.call_oneshot_RECAP_prompt(
            paragraphs,
            tables,
            question,
            model_RECAP_qa or self.model_RECAP_qa,
            memory_context=memory_context,
        )

        # Rule-based selector (treats 0 / 0.0 as valid numeric result)
        has_calc = self.use_calculator and formula_ans != ""
        final_answer = formula_ans if has_calc else (direct_ans or full_reasoning)

        return {
            "question": question,
            "document_uid": document.get("uid", ""),
            "direct_answer": direct_ans,
            "formula": formula,
            "formula_ans": formula_ans,
            "final_answer": final_answer,
            "used_calculator": has_calc,
            "full_reasoning": full_reasoning,
        }

    def load_documents_and_qa(self):
        with open(self.dev_doc_path, "r", encoding="utf-8") as f:
            documents = json.load(f)
        with open(self.dev_qa_path, "r", encoding="utf-8") as f:
            qa_data = json.load(f)
        return documents, qa_data

    def process_qa_input(
        self,
        qa_input,
        documents,
        qa_data,
        model_RECAP_qa,
        checkpoint_path: Optional[str] = None,
        resume: bool = False,
    ):
        doc_map = {doc["uid"]: doc for doc in documents}
        qa_map = {entry["question"]: entry for entry in qa_data}
        done_map: Dict[str, Dict[str, Any]] = {}
        if resume and checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for row in json.load(f):
                    done_map[row["question"]] = row

        results = []
        for item in tqdm(qa_input, desc="Stage 3: RECAP QA"):
            question = item["question"]
            if question in done_map:
                results.append(done_map[question])
                continue
            related_uid = item["related_top1"][0] if item.get("related_top1") else ""
            matching_qa = qa_map.get(question)
            if matching_qa is None:
                continue

            document = doc_map.get(related_uid)
            res = self.answer_single(question, document, model_RECAP_qa=model_RECAP_qa)
            results.append({
                "question": question,
                "document_uid": related_uid,
                "direct_answer": res["direct_answer"],
                "formula_ans": res["formula_ans"],
                "formula": res["formula"],
                "predict_answer": res["final_answer"],
                "true_answer": matching_qa["answer"],
            })
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)
        return results

    def run_QA(self, qa_input, checkpoint_path: Optional[str] = None, resume: bool = False):
        documents, qa_data = self.load_documents_and_qa()
        return self.process_qa_input(
            qa_input,
            documents,
            qa_data,
            self.model_RECAP_qa,
            checkpoint_path=checkpoint_path,
            resume=resume,
        )
