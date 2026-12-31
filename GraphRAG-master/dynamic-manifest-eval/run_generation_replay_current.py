"""IDE replay: fixed latest seed-45 grandfather prompts, no graph or retrieval."""
import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

CONFIG = {
    # Keep the latest seed=45 run directory; do not use the latest seed=44 directory.
    'query_details_path': r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\manifest_dynamic\20261005_184806_215eeea2\query_details.jsonl',
    'method_config': 'Option/Method/HHSRAG.yaml',
    'config_dataset_name': '2WikiMultiHopQA',
    'question_id': '2WikiMultiHopQA:48b29e2c0bb011ebab90acde48001122',
    'stages': ['old_before', 'old_after'],
    'repeats': 3,
    'repack_context': False,
    'replay_mode': 'saved_prompt',  # Exact saved prompt, including original metadata.
}


def fingerprint(value):
    data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def select_rows(path, config):
    if config.get('repack_context') or config.get('replay_mode') != 'saved_prompt':
        raise ValueError('This diagnostic requires repack_context=False and replay_mode=saved_prompt')
    selected = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('question_id') != config['question_id'] or row.get('stage') not in config['stages']:
            continue
        stage = row['stage']
        if stage in selected:
            raise ValueError('Duplicate target record: ' + stage)
        trace = row.get('details', {}).get('answer_trace', {})
        if not isinstance(trace.get('prompt'), str) or not trace['prompt'].strip() or not trace.get('evidence'):
            raise ValueError('Saved prompt/evidence missing: ' + stage)
        # This target uses the ordinary single-call QA branch.
        if trace.get('relation_validation'):
            raise ValueError('A multi-call relation trace requires its own replay protocol')
        selected[stage] = row
    missing = set(config['stages']) - set(selected)
    if missing:
        raise ValueError('Target stages not found: ' + ', '.join(sorted(missing)) +
                         '. Set query_details_path to the latest seed=45 run, not seed=44.')
    return [selected[stage] for stage in config['stages']]


def parse_answer(raw, evidence):
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict) or not isinstance(value.get('answer'), str) or not isinstance(value.get('evidence_ids'), list):
        raise ValueError('Invalid answer JSON')
    answer = value['answer'].strip()
    cites = value['evidence_ids']
    allowed = {e['id'] for e in evidence}
    if not answer or any(not isinstance(c, str) or c not in allowed for c in cites):
        raise ValueError('Empty answer or invalid evidence ID')
    if answer.lower() != 'insufficient evidence' and not cites:
        raise ValueError('Answer without evidence citations')
    return answer, cites


async def main():
    from run_manifest_eval import find_project_root
    root = find_project_root(Path(__file__).resolve().parent)
    if root is None:
        raise FileNotFoundError('Place this file in GraphRAG-master/dynamic-manifest-eval')
    os.chdir(root)
    sys.path.insert(0, str(root))
    path = Path(CONFIG['query_details_path'])
    if not path.is_file():
        raise FileNotFoundError('Set query_details_path to the saved latest seed=45 query_details.jsonl: ' + str(path))
    rows = select_rows(path, CONFIG)  # Validate before any API calls.
    repeats = CONFIG['repeats']
    if not isinstance(repeats, int) or repeats <= 0:
        raise ValueError('repeats must be a positive integer')
    traces = [r['details']['answer_trace'] for r in rows]
    comparison = {
        'same_prompt': traces[0]['prompt'] == traces[1]['prompt'],
        'same_ordered_evidence': traces[0]['evidence'] == traces[1]['evidence'],
        'same_ordered_texts': [(e['id'], e['text']) for e in traces[0]['evidence']] ==
                              [(e['id'], e['text']) for e in traces[1]['evidence']],
    }
    print('Target:', rows[0]['question'], flush=True)
    print('Fixed-input comparison:', comparison, flush=True)
    print('Planned answer calls:', len(rows) * repeats, flush=True)
    from Option.Config2 import Config
    import Core.Provider.OpenaiApi  # Provider registration.
    from Core.Provider.LLMProviderRegister import create_llm_instance
    opt = Config.parse(root / CONFIG['method_config'], dataset_name=CONFIG['config_dataset_name'])
    opt.llm.stream = False
    # Preserve the method configuration to diagnose the original setup.
    # Do not silently change generation temperature during replay.
    llm = create_llm_instance(opt.llm)
    out = path.parent / ('generation_replay_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
    out.mkdir()
    summaries = []
    for row in rows:
        trace = row['details']['answer_trace']
        prompt = trace['prompt']
        evidence = trace['evidence']
        answers = []
        errors = []
        for trial in range(repeats):
            record = {'stage': row['stage'], 'question_id': row['question_id'], 'trial': trial + 1,
                      'prompt_sha256': fingerprint(prompt), 'evidence_sha256': fingerprint(evidence)}
            try:
                raw = await llm.aask(prompt, max_tokens=1024)
                record['raw_response'] = str(raw)
                answer, cites = parse_answer(raw, evidence)
                record.update(status='ok', prediction=answer, evidence_ids=cites)
                answers.append(answer)
                print(row['stage'], trial + 1, answer, flush=True)
            except Exception as exc:
                record.update(status='error', error_type=type(exc).__name__)
                errors.append(type(exc).__name__)
                print(row['stage'], trial + 1, 'ERROR:', type(exc).__name__, flush=True)
            with (out / 'replay.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        summaries.append({'stage': row['stage'], 'question_id': row['question_id'], 'question': row['question'],
                          'original_raw_response': trace.get('raw_response'),
                          'prompt_sha256': fingerprint(prompt), 'evidence_sha256': fingerprint(evidence),
                          'answers': answers, 'answer_counts': dict(Counter(answers)), 'errors': errors,
                          'all_trials_succeeded': len(answers) == repeats,
                          'all_successful_answers_identical': bool(answers) and len(set(answers)) == 1})
        (out / 'summary.json').write_text(json.dumps({
            'input': str(path), 'question_id': CONFIG['question_id'], 'temperature': 0, 'repeats': repeats,
            'repack_context': False, 'replay_mode': 'saved_prompt', 'comparison': comparison,
            'model': getattr(opt.llm, 'model', None), 'results': summaries,
            'note': 'Diagnostic only. Exact saved user prompts and excerpts, current provider/system settings. No retrieval, gold labels, scoring, or answer voting. Three trials cannot prove stability.'
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Replay output:', out, flush=True)


if __name__ == '__main__':
    asyncio.run(main())
