"""IDE diagnostic: replay saved failing final prompt; no graph or benchmark writes."""
import asyncio,json,os,sys,time,traceback
from pathlib import Path
from datetime import datetime
from uuid import uuid4
ROOT=Path(__file__).resolve().parent.parent
FAILURE_PATH=r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\hotpotqa_v1\20261006_130049_d27d4047\query_failures.jsonl'
METHOD_CONFIG=ROOT/'Option/Method/HHSRAG.yaml'
REPEATS = 5
async def main():
    os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    from Option.Config2 import Config
    from Core.Provider.OpenaiApi import OpenAILLM
    rows=[json.loads(x) for x in Path(FAILURE_PATH).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    row=rows[-1];call=row['llm_calls'][-1]
    if not call.get('args'):raise ValueError('No saved final prompt')
    config=Config.parse(METHOD_CONFIG,dataset_name='hotpotqa');config.llm.stream=False
    llm=OpenAILLM(config.llm)
    original_cons_kwargs = llm._cons_kwargs
    probe_state = {'json_mode': False}

    def probe_cons_kwargs(*args, **kwargs):
        request = original_cons_kwargs(*args, **kwargs)

        # 两组都移除自定义停止串
        request.pop('stop', None)

        if probe_state['json_mode']:
            request['response_format'] = {'type': 'json_object'}
        else:
            request.pop('response_format', None)

        return request

    llm._cons_kwargs = probe_cons_kwargs

    out=ROOT/'Results'/'hotpot_response_probe'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]);out.mkdir(parents=True)
    for i in range(REPEATS):
        for group, json_mode in (
                ('B_without_stop', False),
                ('C_json_object', True),
        ):
            probe_state['json_mode'] = json_mode
            responses = []
            llm._response_observer = responses.append

            result = {
                'group': group,
                'repeat': i + 1,
                'source_stage': row['stage'],
                'question_id': row['question_id'],
                'max_tokens': call['kwargs'].get('max_tokens'),
                'json_valid': False,
                'answer_schema_valid': False,
            }
            start = time.perf_counter()

            try:
                raw = await llm.aask(*call['args'], **call['kwargs'])
                result['raw_response'] = raw
                parsed = json.loads(raw) if isinstance(raw, str) else raw

                result['json_valid'] = True
                result['answer_schema_valid'] = (
                        isinstance(parsed, dict)
                        and isinstance(parsed.get('answer'), str)
                        and isinstance(parsed.get('evidence_ids'), list)
                        and all(
                    isinstance(x, str)
                    for x in parsed['evidence_ids']
                )
                )
            except Exception:
                result['traceback'] = traceback.format_exc()

            result['latency_sec'] = time.perf_counter() - start
            result['api_responses'] = responses
            result['observed_api_response_count'] = len(responses)

            with (out / 'probe.jsonl').open('a', encoding='utf-8') as f:
                f.write(
                    json.dumps(result, ensure_ascii=False, default=str)
                    + '\n'
                )

            print(
                group, i + 1,
                'JSON valid:', result['json_valid'],
                'schema valid:', result['answer_schema_valid'],
                flush=True,
            )
    print('诊断结果：',out,'；不替换评测答案。')
if __name__=='__main__':asyncio.run(main())
