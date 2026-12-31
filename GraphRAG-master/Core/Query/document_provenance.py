"""Metadata from currently available corpus text, never question annotations."""
import re

def norm(text):return re.sub(r'\s+',' ',str(text)).strip()
class DocumentRegistry:
    def __init__(self):self.docs={};self.cache={}
    def add(self,ids,texts):
        for ident,text in zip(ids,texts):
            text=str(text); lines=[s.strip() for s in text.splitlines() if s.strip()]
            source=re.search(r'published by (.+?) on (\d{4}-\d{2}-\d{2})',text)
            self.docs[str(ident)]={'doc_id':str(ident),'title':lines[0] if lines else '',
                'source':source.group(1) if source else None,'date':source.group(2) if source else None,
                '_text':norm(text)}
        self.cache.clear()
    def attach(self,records):
        output=[]
        for r in records:
            r=dict(r);text=norm(r.get('text') or r.get('chunk_text') or r.get('content') or '')
            if text not in self.cache:
                hits=[d for d in self.docs.values() if len(text)>=80 and text in d['_text']]
                self.cache[text]=[{k:v for k,v in d.items() if k!='_text'} for d in hits]
            matches=self.cache[text]
            r['document_provenance']=matches[0] if len(matches)==1 else {'doc_id':None,'title':None,'source':None,'date':None,'mapping_status':'ambiguous' if matches else 'unmapped'}
            output.append(r)
        return output

def group_evidence(evidence):
    groups={}
    for e in evidence:
        meta=e.get('document_provenance') or {}
        ident=meta.get('doc_id') or 'unknown:'+str(e.get('chunk_key') or e['id'])
        group=groups.setdefault(ident,{'document':meta,'fragments':[]})
        group['fragments'].append(e)
    return list(groups.values())
