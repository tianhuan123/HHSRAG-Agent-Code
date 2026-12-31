"""修改下面的 CONFIG，然后在 IDE 中直接运行本文件，无需命令行参数。"""
from argparse import Namespace
from pathlib import Path
from convert import prepare, generate, export

# ================= 在这里修改配置 =================
dataset_dir = r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert'
dataset_name = '2WikiMultiHopQA'  # HotpotQA / MuSiQue / 2WikiMultiHopQA
CONFIG = {
    'mode': 'export',          # 按顺序改为 prepare / generate / export
    'dataset': dataset_name,
    'questions_path': str(Path(dataset_dir) / dataset_name / 'Question.json'),
    'corpus_path': str(Path(dataset_dir) / dataset_name / 'Corpus.json'),
    'output_dir': str(Path(dataset_dir) / dataset_name / 'controlled_update_output'),
    'seed': 42,
    'per_type': 3,             # 每类更新问题数量，总数为此值的3倍
    'old_count': 30,            # 固定旧问题数量
    'initial_docs': 0,          # 0=全部可用初始文档，否则严格指定篇数
    'allow_auto_verified': True, # 调试可改True；正式导出默认要求human_approved
    'overwrite_prepared_files': False,
    'llm': {
        'enabled': False,
        'base_url': 'https://api.deepseek.com',  # 填写兼容chat/completions的实际服务地址
        'model': 'deepseek-flash',                  # 填写实际模型名称
        'checker_model': None,                 # 可填另一模型；None表示独立调用同一模型
        'api_key_env': 'apikey',           # 在IDE运行配置的环境变量中设置密钥
        'max_questions': 100,                  # 每次最多处理多少条pending；再次运行可继续
        'candidate_limit': 8, 'document_char_limit': 12000,
        'retrieval_pool_size': 60, 'source_candidate_limit': 4,
        'total_document_char_limit': 96000,  # 所有候选正文的总字符预算
        'confidence_threshold': 0.9, 'review_seed': 42,
        'temperature': 0, 'max_output_tokens': 16384,
        'max_output_tokens_cap': 32768,  # length截断时逐步翻倍，最多重试retries次
        'timeout_sec': 180, 'retries': 2, 'json_mode': True,
        'max_candidates': 100, # 每类最多尝试多少个源问题
    },
}
# ==================================================

def run(config=None):
    config = CONFIG if config is None else config
    mode=config['mode']
    if mode not in ('prepare','generate','export'):
        raise ValueError('mode必须为prepare、generate或export')
    for name in ('per_type','old_count'):
        if type(config[name]) is not int or config[name]<1:
            raise ValueError(name+'必须为正整数')
    if type(config['initial_docs']) is not int or config['initial_docs']<0:
        raise ValueError('initial_docs必须为非负整数')
    out=Path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
    prepared=out/'prepared.json';candidates=out/'candidates.json'
    print('当前阶段：',mode)
    if mode=='prepare':
        if prepared.exists() and not config.get('overwrite_prepared_files',False):
            raise FileExistsError('已有prepared.json，请改mode=generate；重新准备请更换output_dir或设置overwrite_prepared_files=True')
        if config.get('overwrite_prepared_files') and candidates.exists():
            raise FileExistsError('已有生成候选，请更换output_dir，避免重新准备后混用旧候选')
        prepare(Namespace(questions=config['questions_path'],corpus=config.get('corpus_path'),dataset=config['dataset'],out=prepared))
        print('准备完成。将mode改为generate，再点击运行。')
    elif mode=='generate':
        if not prepared.is_file():raise FileNotFoundError('请先运行prepare')
        llm=config['llm']
        generate(Namespace(prepared=prepared,out=candidates,base_url=llm['base_url'],model=llm['model'],verifier_model=llm.get('checker_model') or llm['model'],key_env=llm['api_key_env'],seed=config['seed'],max_candidates=llm['max_candidates']))
        print('候选已保存。核验candidates.json后将mode改为export，再点击运行。')
    else:
        if not prepared.is_file() or not candidates.is_file():raise FileNotFoundError('请先完成prepare和generate')
        export(Namespace(prepared=prepared,candidates=candidates,out=out/'experiment',per_type=config['per_type'],old_count=config['old_count'],initial_docs=config['initial_docs'],seed=config['seed'],allow_auto_verified=config.get('allow_auto_verified',False)))
        print('实验文件目录：', (out/'experiment').resolve())
    return out

if __name__=='__main__':
    run()
