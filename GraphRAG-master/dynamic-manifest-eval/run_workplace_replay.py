"""IDE replay: fixed latest seed-45 relative-workplace prompts, no graph or retrieval."""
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
    # Point to the 19:11 text-result run with structured_validation traces.
    'query_details_path': r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\manifest_dynamic\20261005_190636_b77b72dc\query_details.jsonl',
    'method_config': 'Option/Method/HHSRAG.yaml',
    'config_dataset_name': '2WikiMultiHopQA',
    'question_id': '2WikiMultiHopQA:a1c37dc40bdd11eba7f7acde48001122',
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
        if not trace.get('structured_validation', {}).get('task'):
            raise ValueError('Structured validation task missing: ' + stage)
        selected[stage] = row
    missing = set(config['stages']) - set(selected)
    if missing:
        raise ValueError('Target stages not found: ' + ', '.join(sorted(missing)) +
                         '. Set query_details_path to the latest seed=45 run, not seed=44.')
    return [selected[stage] for stage in config['stages']]


def parse_answer(raw, evidence, spec):
    from Core.Query.structured_answer import validate
    value = json.loads(raw) if isinstance(raw, str) else raw
    return validate(value, spec, evidence)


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
                raw = await llm.aask(prompt, max_tokens=1536)
                record['raw_response'] = str(raw)
                answer, cites, check = parse_answer(raw, evidence, trace['structured_validation']['task'])
                record.update(status='ok', prediction=answer, evidence_ids=cites, structured_check=check)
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
            'input': str(path), 'question_id': CONFIG['question_id'], 'temperature': getattr(opt.llm, 'temperature', None), 'repeats': repeats,
            'repack_context': False, 'replay_mode': 'saved_prompt', 'comparison': comparison,
            'model': getattr(opt.llm, 'model', None), 'results': summaries,
            'note': 'Diagnostic only. Exact saved user prompts and excerpts, current provider/system settings. No retrieval, gold labels, benchmark scoring, or answer voting. Applies the installed structural validator. Three trials cannot prove stability.'
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Replay output:', out, flush=True)


if __name__ == '__main__':
    asyncio.run(main())
