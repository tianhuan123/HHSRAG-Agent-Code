"""Run from project root: python run_chapter4_paper.py --factory my_factory:create ..."""
import argparse
import asyncio
import importlib
import inspect
import json
from pathlib import Path
from Core.Evaluation.DynamicBench.runner import DynamicBenchmarkRunner
from Core.Evaluation.DynamicBench.paper_eval import export_tables


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('--factory', help='module:function returning a fresh engine or adapter dict')
    p.add_argument('--manifest')
    p.add_argument('--method', default='D-HHSRAG')
    p.add_argument('--out', required=True)
    p.add_argument('--merge', nargs='+', help='paper_result.json files; no engine needed')
    a = p.parse_args()
    if a.merge:
        export_tables([json.loads(Path(x).read_text(encoding='utf-8')) for x in a.merge], a.out)
        return
    if not a.factory or not a.manifest:
        p.error('--factory and --manifest required unless --merge')
    module, fn = a.factory.split(':',1)
    manifest = json.loads(Path(a.manifest).read_text(encoding='utf-8'))
    created = getattr(importlib.import_module(module), fn)(manifest)
    if inspect.isawaitable(created):
        created = await created
    adapter = created if isinstance(created, dict) else {'engine': created}
    await DynamicBenchmarkRunner(adapter['engine']).run_paper_protocol(
        manifest, a.out, method=a.method, token_counter=adapter.get('token_counter'),
        update_ready=adapter.get('update_ready'))


if __name__ == '__main__':
    asyncio.run(main())
