import argparse
import json
from pathlib import Path

from tqdm import tqdm

from config import CONFIG
from evaluate import evaluation_prediction_result
from qa import QA_module
from reranker import LLM_reranker
from retriever import Retriever
from utils import (
    filter as filter_chunks,
    get_llm_client,
    load_corpus,
    load_data,
    load_precomputed_query_embeddings,
    save_json_file,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description="MixRAG Batch Retrieval, Reranking, RECAP QA & Evaluation (DocLibRAG)")
    parser.add_argument("--documents_path", type=str, help="Path to documents JSON file")
    parser.add_argument("--qa_path", type=str, help="Path to QA JSON file")
    parser.add_argument("--output_dir", type=str, help="Output file path for stage 3 predictions")
    parser.add_argument("--embedding_corpus_path", type=str, help="Path to embedding_corpus.pkl")
    parser.add_argument("--bm25_corpus_path", type=str, help="Path to bm25_corpus.pkl")
    parser.add_argument(
        "--query_embedding_dir",
        type=str,
        default=None,
        help="Optional folder with precomputed queries.jsonl + *_query_embeddings.npy (e.g., CS313_Result/.../embedding/DocLibRAG/test-questions)",
    )
    parser.add_argument("--top_n_embedding", type=int, help="Top-N documents from dense embedding retrieval")
    parser.add_argument("--top_n_bm25", type=int, help="Top-N documents from BM25 retrieval")
    parser.add_argument("--model_RECAP_qa", type=str, help="LLM model for RECAP QA")
    parser.add_argument("--model_LLM_reranker", type=str, help="LLM model for Reranker")
    parser.add_argument("--prompt_file", type=str, default="qa_RECAP.md", help="Prompt template in src/prompt/")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions (0 = all)")
    parser.add_argument(
        "--ablation",
        type=str,
        choices=["full", "no_bm25", "no_rerank", "no_calc", "naive"],
        default="full",
        help="Ablation / Baseline experiment mode",
    )
    parser.add_argument("--no_debug", action="store_true", help="Disable writing intermediate stage JSON files")
    parser.add_argument("--no_calculator", action="store_true", help="Disable external AST calculator")
    parser.add_argument("--resume", action="store_true", help="Resume from saved stage2/stage3 checkpoints")

    args = parser.parse_args()
    cfg = dict(CONFIG)

    for key in (
        "documents_path",
        "qa_path",
        "output_dir",
        "embedding_corpus_path",
        "bm25_corpus_path",
        "top_n_embedding",
        "top_n_bm25",
        "model_RECAP_qa",
        "model_LLM_reranker",
    ):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    cfg["debugger_mode"] = not args.no_debug
    cfg["use_calculator"] = not args.no_calculator
    cfg["resume"] = args.resume
    cfg["query_embedding_dir"] = args.query_embedding_dir
    cfg["limit"] = args.limit
    cfg["ablation"] = args.ablation
    cfg["prompt_file"] = args.prompt_file

    if args.ablation == "no_bm25":
        cfg["use_bm25"] = False
    elif args.ablation == "no_rerank":
        cfg["use_reranker"] = False
    elif args.ablation == "no_calc":
        cfg["use_calculator"] = False
    elif args.ablation == "naive":
        cfg["use_bm25"] = False
        cfg["use_reranker"] = False
        cfg["use_calculator"] = False

    return cfg


def main():
    config = parse_arguments()
    run_dir = Path(config["output_dir"]).parent
    run_dir.mkdir(parents=True, exist_ok=True)

    stage_1_output_path = str(run_dir / "stage1_output.json")
    stage_1_filtered_path = str(run_dir / "stage1_filtered.json")
    stage_2_output_path = str(run_dir / "stage2_output.json")
    stage_3_output_path = config["output_dir"]
    stage_3_eval_path = str(run_dir / "stage3_evaluate_output.json")

    print("Configuration loaded:")
    safe_cfg = {k: ("***" if k == "api_key" and v else v) for k, v in config.items()}
    print(json.dumps(safe_cfg, indent=2, ensure_ascii=False))

    client = get_llm_client(config)
    documents, qa_dataset = load_data(config["documents_path"], config["qa_path"])
    if config["limit"] > 0:
        qa_dataset = qa_dataset[: config["limit"]]

    total_question_num = len(qa_dataset)
    qa_input = None
    if config["resume"] and Path(stage_2_output_path).exists():
        with open(stage_2_output_path, "r", encoding="utf-8") as f:
            saved_stage2 = json.load(f)
        saved_map = {row["question"]: row for row in saved_stage2 if "question" in row}
        if all(entry.get("question", "") in saved_map for entry in qa_dataset):
            qa_input = [saved_map[entry["question"]] for entry in qa_dataset]
            hit1 = sum(
                1 for idx, item in enumerate(qa_input) if qa_dataset[idx]["document_uid"] in item.get("related_top1", [])
            )
            print(f"[Resume] Loaded completed Stage 2 ({len(qa_input)}/{total_question_num}) from {stage_2_output_path}")
            print(f"Top 1 Hit Rate: {hit1}/{total_question_num} = {hit1 / max(total_question_num, 1):.5f}")

    if qa_input is None:
        df_embedding_doc = load_corpus(config["embedding_corpus_path"])
        df_bm25_doc = load_corpus(config["bm25_corpus_path"])
        precomp_q = (
            load_precomputed_query_embeddings(config["query_embedding_dir"])
            if config.get("query_embedding_dir")
            else None
        )
        if precomp_q is not None:
            print(f"[Precomputed Queries] Loaded {len(precomp_q):,} query embeddings from {config['query_embedding_dir']}")

        our_retriever = Retriever(
            documents=documents,
            df_embedding=df_embedding_doc,
            df_bm25=df_bm25_doc,
            client=client,
            embedding_model=config["embedding_model"],
            embedding_provider=config["embedding_provider"],
            precomputed_query_embeddings=precomp_q,
        )

        stage1_matched = 0
        output_list = []

        for entry in tqdm(qa_dataset, desc=f"Stage 1 Retrieval ({config['ablation']})"):
            question = entry.get("question", "")
            document_id = entry.get("document_uid", "")

            related_uids, related_documents = our_retriever.retrieve_single(
                question=question,
                top_n_embedding=config["top_n_embedding"],
                top_n_bm25=config["top_n_bm25"],
                use_bm25=config["use_bm25"],
            )

            output_list.append({"question": question, "related_doc": related_documents})
            if document_id in related_uids:
                stage1_matched += 1

        print(f"Stage 1 Recall: {stage1_matched}/{total_question_num} = {stage1_matched / max(total_question_num, 1):.5f}")

        if config["debugger_mode"]:
            save_json_file(output_list, stage_1_output_path)

        filter_doc_list = filter_chunks(output_list, max_total_tokens=config["max_rerank_tokens"])
        if config["debugger_mode"]:
            save_json_file(filter_doc_list, stage_1_filtered_path)

        # Stage 2: LLM Reranking (or bypass for no_rerank / naive ablation)
        if config["use_reranker"]:
            rerank_stage = LLM_reranker(
                filter_doc_list,
                config["model_LLM_reranker"],
                qa_dataset,
                total_question_num,
                client,
            )
            qa_input = rerank_stage.run_llm_rerank(
                checkpoint_path=stage_2_output_path if config["debugger_mode"] else None,
                resume=config["resume"],
            )
            rerank_stage.hit_rate_evaluate(qa_input)
        else:
            qa_input = [
                {
                    "question": item["question"],
                    "related_top1": [item["related_doc"][0]["document_uid"]] if item["related_doc"] else [],
                }
                for item in output_list
            ]
            hit1 = sum(
                1 for idx, item in enumerate(qa_input) if qa_dataset[idx]["document_uid"] in item["related_top1"]
            )
            print(f"Top 1 Hit Rate (no rerank): {hit1}/{total_question_num} = {hit1 / max(total_question_num, 1):.5f}")

        if config["debugger_mode"]:
            save_json_file(qa_input, stage_2_output_path)

    # Stage 3: RECAP QA + Optional External Calculator
    qa_stage = QA_module(
        dev_doc_path=config["documents_path"],
        dev_qa_path=config["qa_path"],
        use_calculator=config["use_calculator"],
        model_RECAP_qa=config["model_RECAP_qa"],
        client=client,
        prompt_file=config["prompt_file"],
    )
    stage3_output = qa_stage.run_QA(
        qa_input,
        checkpoint_path=stage_3_output_path,
        resume=config["resume"],
    )
    save_json_file(stage3_output, stage_3_output_path)

    # Stage 4: Evaluation
    if not stage3_output:
        print("No QA predictions produced; skipping evaluation.")
        return

    pred_ans = [str(item.get("predict_answer", "")) for item in stage3_output]
    gold_ans = [str(item.get("true_answer", "")) for item in stage3_output]
    em, f1, true_or_false = evaluation_prediction_result(pred_ans, gold_ans)

    count_true = sum(1 for x in true_or_false if x == "True")
    print(f"Correct: {count_true}/{len(stage3_output)} | Exact Match: {em:.5f} | F1: {f1:.5f}")

    for item, judge in zip(stage3_output, true_or_false):
        item["judge"] = judge
    save_json_file(stage3_output, stage_3_eval_path)


if __name__ == "__main__":
    main()
