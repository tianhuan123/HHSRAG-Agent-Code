"""Read original local dev/aliases; never rewrite labels."""
import json
from pathlib import Path
from official_aliases import load_aliases
BASE=Path(r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert\2WikiMultiHopQA')
OFFICIAL_DEV=BASE/'official_dev.json'
ALIASES=BASE/'id_aliases.json'
TARGET_ID='27c9e0800bdd11eba7f7acde48001122'
if __name__=='__main__':
    rows=json.loads(OFFICIAL_DEV.read_text(encoding='utf-8-sig'))
    matches=[r for r in rows if str(r.get('_id'))==TARGET_ID]
    if len(matches)!=1:raise ValueError('Expected one original record')
    q=matches[0];aliases=load_aliases(ALIASES)
    print(json.dumps({'original_record':q,'answer_aliases':sorted(aliases.get(q.get('answer_id'),[])),
      'note':'Original-source check only. country wording vs dynasty answer remains a conceptual annotation issue; do not replace with India or delete.'},ensure_ascii=False,indent=2))
