import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate.evaluate import get_span_selection_metrics

DEFAULT_CS313_DIR = PROJECT_ROOT / "CS313_Result"
TRAD_MODELS = ("qwen2.5-7b", "gpt-4.1-mini", "gpt-4.1")


def _extract_trad_answer(pred: Any) -> str:
    if isinstance(pred, dict):
        ans = pred.get("answer")
        if isinstance(ans, list):
            return ", ".join(str(a).strip() for a in ans if str(a).strip())
        return str(ans).strip() if ans is not None else ""
    return str(pred).strip() if pred is not None else ""


def find_cs313_files(cs313_dir: Path = DEFAULT_CS313_DIR) -> Dict[str, Optional[Path]]:
    """Locate the CS313_Result artifacts cleanly (supports both extracted folders and .zip archives)."""
    trad_dir = next((p for p in cs313_dir.rglob("results_traditionalRAG") if p.is_dir()), None) if cs313_dir.exists() else None
    trad_zip = next(cs313_dir.rglob("results_traditionalRAG.zip"), None) if cs313_dir.exists() else None
    return {
        "stage2": cs313_dir / "stage2_output.json" if (cs313_dir / "stage2_output.json").exists() else None,
        "stage3_eval": (
            cs313_dir / "stage3_r_evaluate_output.json"
            if (cs313_dir / "stage3_r_evaluate_output.json").exists()
            else None
        ),
        "trad_source": trad_dir or trad_zip,
    }


def _load_gold_map(project_root: Path = PROJECT_ROOT) -> Dict[str, Dict[str, Any]]:
    gold_map: Dict[str, Dict[str, Any]] = {}
    for split, fname in (("dev", "dev_qa.json"), ("test", "test_qa.json")):
        p = project_root / "DocLibRAG" / fname
        if not p.exists():
            continue
        for row in json.loads(p.read_text(encoding="utf-8")):
            q = row.get("question", "")
            if q:
                gold_map[q] = {
                    "document_uid": row.get("document_uid", ""),
                    "answer": row.get("answer", ""),
                    "split": split,
                }
    return gold_map


def load_cs313_comparison(
    cs313_dir: Path = DEFAULT_CS313_DIR,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Load and unify DocLibRAG results from CS313_Result using the repo's shared EM/F1 evaluator."""
    paths = find_cs313_files(cs313_dir)
    if not paths["stage2"] or not paths["stage3_eval"] or not paths["trad_source"]:
        missing = [k for k, v in paths.items() if v is None]
        raise FileNotFoundError(f"Missing required CS313_Result artifacts: {missing} in {cs313_dir}")

    gold_map = _load_gold_map(project_root)
    s2_list = json.loads(paths["stage2"].read_text(encoding="utf-8"))
    s3_list = json.loads(paths["stage3_eval"].read_text(encoding="utf-8"))

    s2_map = {x["question"]: x.get("related_top1", []) for x in s2_list if "question" in x}
    s3_map = {x["question"]: x for x in s3_list if "question" in x}

    trad_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    tatqa_summary: List[Dict[str, Any]] = []
    trad_src = paths["trad_source"]
    if trad_src.is_dir():
        for model in TRAD_MODELS:
            pred_path = trad_src / "DocLibRAG" / model / "predictions.jsonl"
            if pred_path.exists():
                trad_by_model[model] = {
                    rec["question"]: rec
                    for rec in (json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip())
                }
            tatqa_metric = trad_src / "TAT-QA" / model / "metric.json"
            if tatqa_metric.exists():
                m = json.loads(tatqa_metric.read_text(encoding="utf-8"))
                tatqa_summary.append({
                    "system": f"Traditional RAG ({model})",
                    "questions": m.get("questions", 0),
                    "hit1": round(m.get("hit@1", 0.0) * 100, 2),
                    "hit5": round(m.get("hit@5", 0.0) * 100, 2),
                    "em": round(m.get("answer_em", 0.0) * 100, 2),
                    "scale_em": round(m.get("answer_and_scale_em", 0.0) * 100, 2),
                })
    else:
        with zipfile.ZipFile(trad_src, "r") as zf:
            for model in TRAD_MODELS:
                pred_member = f"results_traditionalRAG/DocLibRAG/{model}/predictions.jsonl"
                if pred_member in zf.namelist():
                    rows: Dict[str, Dict[str, Any]] = {}
                    for line in zf.read(pred_member).decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        rows[rec["question"]] = rec
                    trad_by_model[model] = rows

                tatqa_metric = f"results_traditionalRAG/TAT-QA/{model}/metric.json"
                if tatqa_metric in zf.namelist():
                    m = json.loads(zf.read(tatqa_metric).decode("utf-8"))
                    tatqa_summary.append({
                        "system": f"Traditional RAG ({model})",
                        "questions": m.get("questions", 0),
                        "hit1": round(m.get("hit@1", 0.0) * 100, 2),
                        "hit5": round(m.get("hit@5", 0.0) * 100, 2),
                        "em": round(m.get("answer_em", 0.0) * 100, 2),
                        "scale_em": round(m.get("answer_and_scale_em", 0.0) * 100, 2),
                    })

    # Align questions present in MixRAG + all loaded Traditional RAG models
    aligned_records: List[Dict[str, Any]] = []
    ref_model = "gpt-4.1-mini" if "gpt-4.1-mini" in trad_by_model else next(iter(trad_by_model))

    for row in s3_list:
        q = row.get("question", "")
        if not q or q not in trad_by_model[ref_model]:
            continue
        g = gold_map.get(q, {})
        gold_uid = g.get("document_uid", "")
        gold_ans = str(row.get("true_answer", g.get("answer", "")))
        split = g.get("split", "unknown")

        mix_top1_list = s2_map.get(q, [])
        mix_top1 = mix_top1_list[0] if mix_top1_list else ""
        mix_hit1 = bool(gold_uid and mix_top1 == gold_uid)

        mix_full_pred = str(row.get("predict_answer", ""))
        mix_nocalc_pred = str(row.get("direct_answer", ""))
        mix_em, mix_f1 = get_span_selection_metrics(mix_full_pred, gold_ans)
        nocalc_em, nocalc_f1 = get_span_selection_metrics(mix_nocalc_pred, gold_ans)

        trad_entries: Dict[str, Dict[str, Any]] = {}
        for model, m_rows in trad_by_model.items():
            trow = m_rows.get(q, {})
            ret_docs = trow.get("retrieved_documents") or []
            t_top1 = ret_docs[0].get("document_uid", "") if ret_docs else ""
            t_top5 = [d.get("document_uid", "") for d in ret_docs[:5]]
            t_pred = _extract_trad_answer(trow.get("prediction"))
            t_em, t_f1 = get_span_selection_metrics(t_pred, gold_ans)
            trad_entries[model] = {
                "top1_uid": t_top1,
                "hit1": bool(gold_uid and t_top1 == gold_uid),
                "hit5": bool(gold_uid and gold_uid in t_top5),
                "prediction": t_pred,
                "status": trow.get("status", ""),
                "raw_response": str(trow.get("raw_response", "")),
                "em": t_em,
                "f1": t_f1,
            }

        aligned_records.append({
            "question": q,
            "split": split,
            "gold_uid": gold_uid,
            "gold_answer": gold_ans,
            "mixrag": {
                "top1_uid": mix_top1,
                "hit1": mix_hit1,
                "direct_answer": mix_nocalc_pred,
                "formula": str(row.get("formula", "")),
                "formula_ans": row.get("formula_ans", ""),
                "predict_answer": mix_full_pred,
                "em": mix_em,
                "f1": mix_f1,
                "nocalc_em": nocalc_em,
                "nocalc_f1": nocalc_f1,
            },
            "traditional": trad_entries,
        })

    n = max(len(aligned_records), 1)
    summary_rows: List[Dict[str, Any]] = []
    for model in TRAD_MODELS:
        if model not in trad_by_model:
            continue
        hit1 = sum(1 for r in aligned_records if r["traditional"][model]["hit1"])
        hit5 = sum(1 for r in aligned_records if r["traditional"][model]["hit5"])
        em = sum(r["traditional"][model]["em"] for r in aligned_records)
        f1 = sum(r["traditional"][model]["f1"] for r in aligned_records)
        summary_rows.append({
            "system": f"Traditional RAG ({model})",
            "questions": len(aligned_records),
            "hit1_pct": round(hit1 / n * 100, 2),
            "hit5_pct": round(hit5 / n * 100, 2),
            "em_pct": round(em / n * 100, 2),
            "f1_pct": round(f1 / n * 100, 2),
        })

    mix_hit1_cnt = sum(1 for r in aligned_records if r["mixrag"]["hit1"])
    nocalc_em_sum = sum(r["mixrag"]["nocalc_em"] for r in aligned_records)
    nocalc_f1_sum = sum(r["mixrag"]["nocalc_f1"] for r in aligned_records)
    full_em_sum = sum(r["mixrag"]["em"] for r in aligned_records)
    full_f1_sum = sum(r["mixrag"]["f1"] for r in aligned_records)

    summary_rows.append({
        "system": "MixRAG - No Calculator (direct_answer)",
        "questions": len(aligned_records),
        "hit1_pct": round(mix_hit1_cnt / n * 100, 2),
        "hit5_pct": None,
        "em_pct": round(nocalc_em_sum / n * 100, 2),
        "f1_pct": round(nocalc_f1_sum / n * 100, 2),
    })
    summary_rows.append({
        "system": "MixRAG Full (H-RCL + Rerank + RECAP + AST)",
        "questions": len(aligned_records),
        "hit1_pct": round(mix_hit1_cnt / n * 100, 2),
        "hit5_pct": None,
        "em_pct": round(full_em_sum / n * 100, 2),
        "f1_pct": round(full_f1_sum / n * 100, 2),
    })

    return {
        "aligned_count": len(aligned_records),
        "summary_doclibrag": summary_rows,
        "summary_tatqa": tatqa_summary,
        "records": aligned_records,
        "trad_models": [m for m in TRAD_MODELS if m in trad_by_model],
    }


def main():
    parser = argparse.ArgumentParser(description="Unified offline evaluation on CS313_Result ($0 API)")
    parser.add_argument("--cs313_dir", type=str, default=str(DEFAULT_CS313_DIR))
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "result" / "cs313_unified_summary.json"),
    )
    args = parser.parse_args()

    data = load_cs313_comparison(Path(args.cs313_dir))
    print(f"\n=== DocLibRAG Unified Evaluation ({data['aligned_count']} aligned questions, repo evaluator) ===")
    print(f"{'System':<44} | {'HiT@1':>7} | {'HiT@5':>7} | {'EM':>7} | {'F1':>7}")
    print("-" * 82)
    for row in data["summary_doclibrag"]:
        h5 = f"{row['hit5_pct']:6.2f}%" if row["hit5_pct"] is not None else "    -  "
        print(f"{row['system']:<44} | {row['hit1_pct']:6.2f}% | {h5} | {row['em_pct']:6.2f}% | {row['f1_pct']:6.2f}%")

    if data["summary_tatqa"]:
        print("\n=== TAT-QA Traditional RAG Summary (from metric.json) ===")
        for row in data["summary_tatqa"]:
            print(
                f"{row['system']:<32} | Q={row['questions']} | "
                f"HiT@1={row['hit1']:.2f}% | HiT@5={row['hit5']:.2f}% | "
                f"EM={row['em']:.2f}% | ScaleEM={row['scale_em']:.2f}%"
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save compact summary + sample MixRAG-win / MixRAG-loss error-analysis cases
    wins = [
        {
            "question": r["question"],
            "split": r["split"],
            "gold_answer": r["gold_answer"],
            "trad_gpt41mini": r["traditional"].get("gpt-4.1-mini", {}).get("prediction", ""),
            "mixrag_pred": r["mixrag"]["predict_answer"],
            "mixrag_formula": r["mixrag"]["formula"],
            "mixrag_hit1": r["mixrag"]["hit1"],
        }
        for r in data["records"]
        if r["mixrag"]["em"] == 1.0 and r["traditional"].get("gpt-4.1-mini", {}).get("em", 0.0) == 0.0
    ]
    calc_rescued = [
        {
            "question": r["question"],
            "gold_answer": r["gold_answer"],
            "direct_answer": r["mixrag"]["direct_answer"],
            "formula": r["mixrag"]["formula"],
            "formula_ans": r["mixrag"]["formula_ans"],
        }
        for r in data["records"]
        if r["mixrag"]["em"] == 1.0 and r["mixrag"]["nocalc_em"] == 0.0
    ]
    payload = {
        "aligned_count": data["aligned_count"],
        "summary_doclibrag": data["summary_doclibrag"],
        "summary_tatqa": data["summary_tatqa"],
        "mixrag_wins_over_gpt41mini_count": len(wins),
        "calculator_rescued_count": len(calc_rescued),
        "sample_mixrag_wins": wins[:15],
        "sample_calculator_rescued": calc_rescued[:15],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved unified summary & error-analysis samples to: {out_path}")
    print(f"MixRAG wins over Traditional RAG (gpt-4.1-mini): {len(wins)} | Rescued by AST Calculator: {len(calc_rescued)}")


if __name__ == "__main__":
    main()
