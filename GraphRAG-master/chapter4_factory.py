"""Factory using the configuration entry already present in the supplied main.py."""
from pathlib import Path
import tempfile
from Option.Config2 import Config
from Core.GraphRAG import GraphRAG


def create(manifest):
    config_path = Path(manifest.get('config_path', 'Option/Method/HHSRAG.yaml'))
    opt = Config.parse(config_path, dataset_name=manifest['dataset'].lower())
    # Allocate an empty working directory for this run; never delete user indexes.
    opt.working_dir = tempfile.mkdtemp(prefix='chapter4-paper-')
    Path(opt.working_dir, opt.exp_name).mkdir(parents=True, exist_ok=True)
    engine = GraphRAG(config=opt)
    # LLM transport is absent from supplied sources. Return token_counter only
    # after connecting actual API usage or an audited cumulative cost manager.
    return {'engine': engine}
