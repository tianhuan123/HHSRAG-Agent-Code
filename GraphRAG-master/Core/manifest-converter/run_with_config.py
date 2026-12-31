"""Edit CONFIG below, then run this file in your IDE. No CLI or GUI.
Keep build_dynamic_manifest.py and evidence_tools.py in the same folder.
"""
from pathlib import Path
import json
from build_dynamic_manifest import load_records, convert
from evidence_tools import prepare, merge, write

# ================== 在这里修改配置 ==================
dataset_dir = r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert'
dataset_name = '2WikiMultiHopQA'  # hotpotqa / musique / 2WikiMultiHopQA
DATASET_LABELS = {'hotpotqa':'HotpotQA','musique':'MuSiQue','2WikiMultiHopQA':'2WikiMultiHopQA'}
CONFIG = {
    'dataset': DATASET_LABELS[dataset_name],
    'corpus_path': dataset_dir + rf'\{dataset_name}\Corpus.json',
    'questions_path': dataset_dir + rf'\{dataset_name}\Question.json',
    'output_dir': dataset_dir + rf'\{dataset_name}\official_dynamic_output',
    'original_evidence_path': None,
    'mode': 'prepare',  # prepare / llm_verify / convert
    'old_count': 10, 'new_count': 10, 'seed': 42, 'top_k': 20,
    'holdout': 'one',
    'strict_counts': True,       # 无法选满10+10时明确报错
    'require_all_verified': True,
    'auto_convert_if_all_original': True,
    'overwrite_prepared_files': False,
    'use_llm_verified': False,  # 使用单独保存的LLM核验映射，保留其标注来源|False不读取旧的LLM证据映射
    'auto_convert_after_llm': False,
    'llm': {
        'enabled': False,
        'base_url': 'https://api.deepseek.com',  # 填写兼容chat/completions的实际服务地址
        'model': 'deepseek-flash',                  # 填写实际模型名称
        'checker_model': None,                 # 可填另一模型；None表示独立调用同一模型
        'api_key_env': 'LLM_API_KEY',           # 在IDE运行配置的环境变量中设置密钥
        'max_questions': 100,                  # 每次最多处理多少条pending；再次运行可继续
        'candidate_limit': 8, 'document_char_limit': 12000,
        'retrieval_pool_size': 60, 'source_candidate_limit': 4,
        'total_document_char_limit': 96000,  # 所有候选正文的总字符预算
        'confidence_threshold': 0.9, 'review_seed': 42,
        'temperature': 0, 'max_output_tokens': 16384,
        'max_output_tokens_cap': 32768,  # length截断时逐步翻倍，最多重试retries次
        'timeout_sec': 180, 'retries': 2, 'json_mode': True,
    },
}
# ====================================================


def build_verified(config, out, corpus):
    questions = load_records(out / 'questions_with_ids.json')
    mapping_name='evidence_llm_review.json' if config.get('use_llm_verified',False) else 'evidence_review.json'
    mapping = load_records(out / mapping_name)
    verified, audit = merge(questions, mapping, corpus, config['require_all_verified'],
                            allow_llm_verified=config.get('use_llm_verified',False))
    write(out / 'questions_verified.json', verified)
    write(out / 'evidence_merge_audit.json', audit)
    print(f'已接入证据：{audit["included"]}；未核验/排除：{audit["excluded"]}')
    if not verified:
        raise ValueError('无可用证据。请核验evidence_review.json，设置mode=convert后重新运行。')
    manifest, catalog, report = convert(
        verified, corpus, config['dataset'], config['old_count'], config['new_count'],
        config['seed'], 2, config['holdout'], config['strict_counts'])
    manifest['protocol']['evidence_mapping_file'] = mapping_name
    manifest['protocol']['llm_evidence_used'] = any(q.get('evidence_status')=='llm_approved' for q in verified)
    report['evidence_merge'] = audit
    write(out / 'manifest.json', manifest)
    write(out / 'document_catalog.json', catalog)
    write(out / 'conversion_report.json', report)
    print(f'完成：旧问题{report["old_selected"]}，更新问题{report["update_selected"]}')
    if not report['counts_complete']:
        print('注意：实际样本数未达目标，请查看conversion_report.json。')
    print('manifest路径：', (out / 'manifest.json').resolve())
    return manifest


def run(config=CONFIG):
    if config['dataset'] not in ('HotpotQA', 'MuSiQue', '2WikiMultiHopQA'):
        raise ValueError('dataset标签无效')
    if config['mode'] not in ('prepare', 'convert', 'llm_verify'):
        raise ValueError('mode必须为prepare、llm_verify或convert')
    for key in ('old_count', 'new_count', 'top_k'):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(key + '必须为正整数')
    if config['holdout'] not in ('one', 'all'):
        raise ValueError('holdout必须为one或all')
    corpus_path = Path(config['corpus_path'])
    if not corpus_path.is_file():
        raise FileNotFoundError('找不到corpus文件：' + str(corpus_path))
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_records(corpus_path)
    if config['mode'] == 'llm_verify':
        from llm_evidence_verifier import verify_file
        _, counts=verify_file(out / 'evidence_review.json',corpus,out,config['llm'])
        print('LLM核验汇总：',counts)
        if sum(counts.get(k,0) for k in ('original_annotation','approved','llm_approved'))==0:
            print('没有可用证据，跳过manifest转换。请查看上方错误及llm_verification_log.jsonl。')
            return None
        if config.get('auto_convert_after_llm',True):
            usable=sum(counts.get(k,0) for k in ('original_annotation','approved','llm_approved'))
            if usable<2:
                print('已保存核验结果；样本不足以组成旧/更新两个问题集，暂不转换。')
                return None
            try:
                return build_verified(dict(config,use_llm_verified=True),out,corpus)
            except ValueError as exc:
                if 'Cannot form nonempty old and update question sets' not in str(exc):raise
                print('已保存核验结果；当前支持文档无法组成旧/更新问题集，继续积累核验样本。')
                return None
        return None
    if config['mode'] == 'convert':
        print('读取已准备/核验的文件，生成manifest……')
        return build_verified(config, out, corpus)
    questions_path = Path(config['questions_path'])
    if not questions_path.is_file():
        raise FileNotFoundError('找不到question文件：' + str(questions_path))
    prepared = [out / name for name in ('questions_with_ids.json', 'evidence_review.json', 'evidence_catalog.json')]
    if any(p.exists() for p in prepared) and not config['overwrite_prepared_files']:
        raise FileExistsError('输出目录已有准备文件。核验后请改mode=convert；需重新准备请换output_dir。')
    original_path = config.get('original_evidence_path')
    original = load_records(original_path) if original_path else None
    questions, review, catalog = prepare(load_records(questions_path), corpus,
        config['dataset'], config['top_k'], original)
    for path, data in zip(prepared, (questions, review, catalog)):
        write(path, data)
    write(out / 'run_config.json', config)
    print('重复问题合并：',catalog.get('deduplication',{}).get('removed_duplicates',0))
    write(out / 'duplicate_report.json',catalog.get('deduplication',{}))
    print('冲突问题排除：',catalog.get('deduplication',{}).get('excluded_conflict_questions',0))
    print('MuSiQue段落关联：',catalog.get('musique_association',{}))
    print(f'原证据恢复：{catalog["original_recovered"]}；待核验：{catalog["pending"]}')
    if catalog['pending'] == 0 and config['auto_convert_if_all_original']:
        return build_verified(dict(config,use_llm_verified=False), out, corpus)
    print('准备完成，尚未生成正式manifest。')
    print('核验文件：', (out / 'evidence_review.json').resolve())
    print('全文目录：', (out / 'evidence_catalog.json').resolve())
    print('保存核验结果后，将CONFIG中的mode改为convert，再点击运行。')
    return None


if __name__ == '__main__':
    run()
