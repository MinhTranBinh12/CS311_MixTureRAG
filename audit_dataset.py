"""Person 1: audit DocLibRAG and prepare the shared 40-QA / 100-document split.
Run from any directory: python audit_dataset.py [--review]
Only local files are read; no API calls are made.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'DocLibRAG'
OUT = ROOT / 'result' / 'dataset_audit'
FIELDS = ['index', 'question_uid', 'question', 'answer', 'document_uid',
          'evidence_type', 'requires_calculation', 'notes']


def load_list(path: Path) -> list:
    with path.open(encoding='utf-8-sig') as f:
        value = json.load(f)
    if not isinstance(value, list):
        raise ValueError(f'{path.name}: expected JSON array')
    if any(not isinstance(row, dict) for row in value):
        raise ValueError(f'{path.name}: expected JSON objects in array')
    return value


def validate_docs(docs: list) -> dict:
    seen = {}
    for i, doc in enumerate(docs, 1):
        uid = doc.get('uid')
        if not isinstance(uid, str) or not uid:
            raise ValueError(f'Document {i}: invalid or missing uid')
        if uid in seen:
            raise ValueError(f'Duplicate document uid: {uid}')
        for field in ('paragraphs', 'tables'):
            data = doc.get(field)
            if not isinstance(data, list) or any(not isinstance(x, str) for x in data):
                raise ValueError(f'Document {uid}: {field} must be a list of strings')
        seen[uid] = doc
    return seen


def validate_qa(qa: list, label: str, by_uid: dict) -> list:
    seen = set()
    missing = []
    for i, q in enumerate(qa, 1):
        for key in ('question_uid', 'question', 'document_uid'):
            if not isinstance(q.get(key), str) or not q[key].strip():
                raise ValueError(f'{label} row {i}: missing or invalid {key}')
        if 'answer' not in q or q['answer'] is None:
            raise ValueError(f'{label} row {i}: missing answer')
        uid = q['question_uid']
        if uid in seen:
            raise ValueError(f'{label}: duplicate question_uid {uid}')
        seen.add(uid)
        if q['document_uid'] not in by_uid:
            missing.append(uid)
    return missing


def choose_docs(docs: list, questions: list) -> tuple[list, int]:
    # Same selection and ordering as src/preprocess/corpus_construction.py.
    gold = {q['document_uid'] for q in questions}
    gold_docs = [d for d in docs if d['uid'] in gold]
    distractors = [d for d in docs if d['uid'] not in gold]
    selected = gold_docs + distractors[:max(0, 100-len(gold_docs))]
    if len(questions) != 40 or len(selected) != 100 or len(gold_docs) != len(gold):
        raise ValueError('Shared split cannot be formed: need 40 QA, 100 docs, all gold docs.')
    return selected, len(gold_docs)


def answer_text(value):
    return value if isinstance(value, (str, int, float)) else json.dumps(value, ensure_ascii=False)


def write_outputs(questions: list, selected: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / 'audit_40_questions.csv'
    previous = {}
    if csv_path.exists():
        with csv_path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not set(FIELDS).issubset(reader.fieldnames or []):
                raise ValueError(f'Existing CSV has different columns: {csv_path}; back it up first.')
            previous = {r['question_uid']: r for r in reader}
        if set(previous) != {q['question_uid'] for q in questions}:
            raise ValueError('Existing CSV has different question IDs. Back it up before regenerating.')
        for q in questions:
            old = previous[q['question_uid']]
            if (old['question'] != q['question'] or old['document_uid'] != q['document_uid']
                    or old['answer'] != str(answer_text(q['answer']))):
                raise ValueError('Existing CSV question/answer/document changed; back it up before regenerating.')
    # Write to temporary file then replace; preserve manual labels on reruns.
    temp = csv_path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, q in enumerate(questions, 1):
            old = previous.get(q['question_uid'], {})
            writer.writerow({'index': i, 'question_uid': q['question_uid'],
                'question': q['question'], 'answer': answer_text(q['answer']),
                'document_uid': q['document_uid'],
                **{k: old.get(k, '') for k in FIELDS[-3:]}})
    temp.replace(csv_path)
    ids = [d['uid'] for d in selected]
    path = OUT / 'selected_uids.json'
    path.write_text(json.dumps(ids, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved:', csv_path.relative_to(ROOT))
    print('Saved:', path.relative_to(ROOT))
    print('Ordered UID SHA256:', hashlib.sha256('\n'.join(ids).encode()).hexdigest())


def safe_table(raw: str) -> str:
    # Render only inert HTML table structure; do not copy scripts, event handlers,
    # links, external resource URLs, or arbitrary HTML attributes from the data.
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag
    soup = BeautifulSoup(raw, 'html.parser')
    allowed = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'td', 'th', 'caption', 'br'}
    def render(node):
        if isinstance(node, Comment):
            return ''
        if isinstance(node, NavigableString):
            return html.escape(str(node))
        if not isinstance(node, Tag):
            return ''
        if node.name in {'script', 'style', 'iframe', 'object', 'embed'}:
            return ''
        children = ''.join(render(child) for child in node.children)
        if node.name not in allowed:
            return children
        if node.name == 'br':
            return '<br>'
        attrs = ''
        if node.name in {'td', 'th'}:
            for key in ('rowspan', 'colspan'):
                val = str(node.get(key, ''))
                if val.isdigit() and 1 <= int(val) <= 1000:
                    attrs += f' {key}="{int(val)}"'
        return f'<{node.name}{attrs}>{children}</{node.name}>'
    tables = soup.find_all('table')
    top_tables = [t for t in tables if not t.find_parent('table')]
    if not top_tables:
        return '<pre>' + html.escape(raw) + '</pre>'
    return ''.join(render(t) for t in top_tables)


def write_review(questions: list, by_uid: dict) -> None:
    # Optional local evidence viewer, not a deliverable and not an auto-labeler.
    folder = ROOT / 'logs'
    folder.mkdir(exist_ok=True)
    target = folder / 'dataset_audit_review.html'
    esc = lambda x: html.escape(str(x))
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocLibRAG | Evidence review</title><style>
body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#172033;background:#f8fafc}
details{background:white;border:1px solid #cbd5e1;border-radius:8px;margin:12px 0;padding:14px}summary{cursor:pointer;font-weight:600}p{white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse;font-size:14px;margin-bottom:20px}td,th{border:1px solid #b8c3d2;padding:6px 9px;vertical-align:top}th{background:#e7eef8}.table-wrap{overflow:auto}h3{margin-top:28px}code{font-size:12px}a{color:#174ea6}pre{white-space:pre-wrap}
</style><body><h1>DocLibRAG — 40-question evidence review</h1>
<p>Expand a question to inspect its gold document. Enter labels in audit_40_questions.csv. Use Text, Table, Both, or Unclear; calculation Yes, No, or Unclear. The viewer does not infer labels.</p>''']
    for i, q in enumerate(questions, 1):
        doc = by_uid[q['document_uid']]
        parts.append(f'<details id="q{i}"><summary>Q{i:02d} — {esc(q["question"])}</summary>')
        parts.append(f'<p><b>Gold answer:</b> {esc(answer_text(q["answer"]))}<br><b>Document UID:</b> <code>{esc(q["document_uid"])}</code></p>')
        parts.append('<h3>Text paragraphs (zero-based index)</h3>')
        for j, p in enumerate(doc['paragraphs']):
            parts.append(f'<p><b>P{j}</b> — {esc(p)}</p>')
        parts.append('<h3>Tables (zero-based index)</h3>')
        for j, table in enumerate(doc['tables']):
            parts.append(f'<h4>T{j}</h4><div class="table-wrap">{safe_table(table)}</div>')
        parts.append('</details>')
    parts.append('</body></html>')
    target.write_text('\n'.join(parts), encoding='utf-8')
    print('Optional local evidence viewer:', target.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', action='store_true', help='Generate a local HTML evidence viewer in logs/')
    args = parser.parse_args()
    docs = load_list(DATA / 'Documents.json')
    by_uid = validate_docs(docs)
    print('=== DATASET STATISTICS (actual files) ===')
    print('Documents:', len(docs))
    print('All document tables:', sum(len(d['tables']) for d in docs))
    print('All document paragraphs:', sum(len(d['paragraphs']) for d in docs))
    splits = {}
    for name in ('train', 'dev', 'test'):
        rows = load_list(DATA / f'{name}_qa.json')
        missing = validate_qa(rows, name, by_uid)
        splits[name] = rows
        print(f'{name}_qa: {len(rows)} | Missing document references: {len(missing)}')
    print('Total QA:', sum(map(len, splits.values())))
    print('=== SCALABILITY FILES ===')
    paths = sorted(DATA.rglob('documents-*.json'))
    if not paths:
        print('No documents-*.json files found')
    for path in paths:
        print(path.relative_to(ROOT), len(load_list(path)))
    questions = splits['test'][:40]
    missing = validate_qa(questions, 'test[:40]', by_uid)
    if missing:
        raise ValueError(f'First 40 QA have missing gold document references: {missing}')
    selected, n_gold = choose_docs(docs, questions)
    print('=== COMMON TEST SET ===')
    print('Questions:', len(questions))
    print('Gold documents:', n_gold)
    print('Distractors:', len(selected) - n_gold)
    print('Total selected documents:', len(selected))
    print('Missing document references (first 40):', len(missing))
    print('Total selected tables:', sum(len(d['tables']) for d in selected))
    print('Total selected paragraphs:', sum(len(d['paragraphs']) for d in selected))
    write_outputs(questions, selected)
    if args.review:
        write_review(questions, by_uid)
    print('DATASET AUDIT PASSED (schema and shared split; manual labels still need review)')


if __name__ == '__main__':
    main()
