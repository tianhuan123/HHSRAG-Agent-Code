"""Independent update protocol for thesis tables 4.3 and 4.4.
No custom method-specific quality scores; missing resource metrics stay null.
"""
import asyncio
import csv
import inspect
import json
import os
import threading
import time
from pathlib import Path
from .qa_metrics import score_answer

DATASETS = ('HotpotQA', 'MuSiQue', '2WikiMultiHopQA')
STABILITY = ('OE-B', 'OE-A', 'OF-B', 'OF-A', 'UE', 'UF')
EFFICIENCY = ('UT', 'IT', 'OT', 'QL', 'MEM')


def validate_manifest(m):
    if m.get('dataset') not in DATASETS:
        raise ValueError('dataset must be one of ' + ', '.join(DATASETS))
    if not m.get('fresh_engine_confirmed'):
        raise ValueError('Use a fresh engine/storage directory, then set fresh_engine_confirmed=true')
    for key in ('initial_docs', 'update_docs'):
        if not isinstance(m.get(key), list) or not m[key] or any(not isinstance(x, str) or not x.strip() for x in m[key]):
            raise ValueError(key + ' must be a nonempty list of document strings')
    seen = set()
    for group in ('old_questions', 'updated_questions'):
        if not isinstance(m.get(group), list) or not m[group]:
            raise ValueError(group + ' must be nonempty')
        for q in m[group]:
            if not q.get('id') or q['id'] in seen:
                raise ValueError('Question IDs must be nonempty and unique')
            seen.add(q['id'])
            if not isinstance(q.get('question'), str) or not q['question'].strip():
                raise ValueError('Question text required')
            if not isinstance(q.get('answers'), list) or not q['answers'] or any(not isinstance(a, str) or not a.strip() for a in q['answers']):
                raise ValueError('answers must contain nonempty gold/alias strings')
    if m.get('old_questions_unaffected') is not True:
        raise ValueError('Manually confirm old questions are unaffected by updates')
    return m


class UsageLedger:
    """Record every billed LLM attempt at the transport layer, including retries.
    Instantiate per engine. Never feed embedding usage into this ledger.
    """
    def __init__(self):
        self.input_tokens = self.output_tokens = 0
        self.missing_usage = 0
        self.lock = threading.Lock()

    def record(self, input_tokens=None, output_tokens=None):
        with self.lock:
            if input_tokens is None or output_tokens is None:
                self.missing_usage += 1
            else:
                if input_tokens < 0 or output_tokens < 0:
                    raise ValueError('Negative token usage')
                self.input_tokens += int(input_tokens)
                self.output_tokens += int(output_tokens)

    def snapshot(self):
        with self.lock:
            return {'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens,
                    'missing_usage': self.missing_usage}


class PeakRSS:
    """Sample current process RSS in MiB; GPU/server/child-process memory excluded."""
    def __init__(self, interval=0.02):
        self.interval = max(float(interval), 0.001)
        self.peak = None
        self.error = None
        self.stop_event = threading.Event()
        self.thread = None

    def _sample(self):
        try:
            value = self.process.memory_info().rss / (1024 ** 2)
            self.peak = max(self.peak or 0, value)
        except Exception as exc:
            self.error = repr(exc)

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        try:
            import psutil
            self.process = psutil.Process(os.getpid())
            self._sample()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        except Exception as exc:
            self.error = repr(exc)
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
            self._sample()
        if self.error:
            self.peak = None


async def _call(fn, *args):
    result = fn(*args)
    return await result if inspect.isawaitable(result) else result


async def _evaluate(runner, questions, dataset):
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        try:
            raw = await runner._query_with_details(q['question'])
            prediction = runner._extract_pred(raw)
            scores = score_answer(prediction, q['answers'], dataset)
            status, error = 'ok', None
        except Exception as exc:
            prediction = ''
            scores = {'em': 0.0, 'f1': 0.0}
            status, error = 'error', repr(exc)
        rows.append(dict(q, prediction=prediction, **scores, status=status,
                         error=error, latency_sec=time.perf_counter()-t0))
    return rows


def _mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def _usage_delta(before, after):
    if before is None or after is None:
        return None, None
    if after.get('missing_usage', 0) != before.get('missing_usage', 0):
        return None, None
    values = [after[k]-before[k] for k in ('input_tokens', 'output_tokens')]
    if any(v < 0 for v in values):
        raise ValueError('Token counter reset during update; use a cumulative counter')
    return tuple(v/1000 for v in values)


async def run_protocol(runner, manifest, out_dir, *, method='D-HHSRAG', token_counter=None, update_ready=None):
    m = validate_manifest(manifest)
    if runner._static_built:
        raise ValueError('This runner already built a corpus; start a fresh experiment')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fresh-engine assertion is user-managed: do not destroy an existing index.
    with PeakRSS() as memory:
        await runner.build_static_corpus_once([], base_docs=m['initial_docs'])
        before = await _evaluate(runner, m['old_questions'], m['dataset'])
        usage_before = await _call(token_counter) if token_counter else None
        t0 = time.perf_counter()
        try:
            update_result = await runner.digimon.dynamic_insert(m['update_docs'])
            if update_ready:
                await _call(update_ready)
            ut = time.perf_counter()-t0
        except Exception as exc:
            failure = {'dataset': m['dataset'], 'method': method, 'status': 'update_error',
                       'error': repr(exc), 'old_before': before}
            (out_dir/'update_error.json').write_text(json.dumps(failure, ensure_ascii=False, indent=2))
            raise
        usage_after = await _call(token_counter) if token_counter else None
        it, ot = _usage_delta(usage_before, usage_after)
        after = await _evaluate(runner, m['old_questions'], m['dataset'])
        updated = await _evaluate(runner, m['updated_questions'], m['dataset'])
    # QL is measured over all post-update questions, including failed calls.
    rows = after + updated
    result = {
        'dataset': m['dataset'], 'method': method, 'status': 'ok',
        'stability': {'OE-B': 100*_mean(before, 'em'), 'OE-A': 100*_mean(after, 'em'),
                      'OF-B': 100*_mean(before, 'f1'), 'OF-A': 100*_mean(after, 'f1'),
                      'UE': 100*_mean(updated, 'em'), 'UF': 100*_mean(updated, 'f1')},
        'efficiency': {'UT': ut, 'IT': it, 'OT': ot, 'QL': _mean(rows, 'latency_sec'), 'MEM': memory.peak},
        'old_before': before, 'old_after': after, 'updated': updated,
        'metadata': {'old_count': len(before), 'updated_count': len(updated),
                     'update_doc_count': len(m['update_docs']),
                     'query_errors': sum(r['status']=='error' for r in before+rows),
                     'rss_sampling_interval_sec': memory.interval, 'rss_error': memory.error,
                     'memory_unit': 'MiB (1024^2 bytes)',
                     'memory_scope': 'current process, initial build through post-update evaluation',
                     'tokens_available': it is not None, 'ql_scope': 'all post-update old and updated questions',
                     'update_readiness': 'callback' if update_ready else 'dynamic_insert return',
                     'answer_metric': 'normalized answer EM and token F1; aliases max',
                     'update_result': update_result},
    }
    (out_dir/'paper_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    export_tables([result], out_dir)
    return result


def export_tables(results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    methods = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        pair = (r['method'], r['dataset'])
        if pair in index:
            raise ValueError('Duplicate method/dataset: aggregate repetitions explicitly first')
        index[pair] = r
        if r['method'] not in methods:
            methods.append(r['method'])
    def fmt(v):
        return '--' if v is None else f'{v:.2f}'
    def escape(s):
        return s.replace('\\', r'\textbackslash{}').replace('&', r'\&').replace('_', r'\_').replace('%', r'\%').replace('#', r'\#')
    for number, group, fields, caption in (
        (3, 'stability', STABILITY, '更新前后的问答稳定性'),
        (4, 'efficiency', EFFICIENCY, '更新与查询效率')):
        stem = f'table4-{number}'
        with (out_dir/(stem+'.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['Method', 'Dataset', *fields])
            for method in methods:
                for dataset in DATASETS:
                    r = index.get((method,dataset))
                    writer.writerow([method,dataset,*[r[group].get(k) if r else '' for k in fields]])
        n = len(fields)
        tex = [r'\begin{table}[htbp]', r'\centering', '\\caption{'+caption+'}',
               '\\label{tab:4-'+str(number)+'}', r'\setlength{\tabcolsep}{4pt}',
               r'\resizebox{\textwidth}{!}{%', '\\begin{tabular}{l'+'c'*(3*n)+'}', r'\toprule',
               '方法 & '+' & '.join('\\multicolumn{'+str(n)+'}{c}{'+d+'}' for d in DATASETS)+r' \\',
               ' & '+' & '.join(list(fields)*3)+r' \\', r'\midrule']
        for method in methods:
            values = []
            for dataset in DATASETS:
                r = index.get((method,dataset))
                values.extend(fmt(r[group].get(k)) if r else '--' for k in fields)
            tex.append(escape(method)+' & '+' & '.join(values)+r' \\')
        tex.extend([r'\bottomrule', r'\end{tabular}}', r'\end{table}'])
        (out_dir/(stem+'.tex')).write_text('\n'.join(tex)+'\n', encoding='utf-8')
