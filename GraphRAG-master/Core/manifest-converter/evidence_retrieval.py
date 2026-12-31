"""Question-only retrieval and exact-span excerpts; no gold-answer expansion."""
import re
from evidence_tools import BM25, tokens

VERSION = 'source-diverse-query-windows-v1'
SOURCES = ('The Age', 'The Verge', 'TechCrunch', 'Wired', 'Fortune',
           'Reuters', 'BBC', 'CNN', 'The Guardian', 'The New York Times',
           'The Washington Post', 'Bloomberg', 'Engadget', 'CNET')
STOP = set('the a an is are was were in on of to and or for from by with did does do what which who how it that this'.split())


def excerpt(text, question, budget):
    """Retain head/footer and highest question-overlap exact body windows."""
    if len(text) <= budget:return text
    if budget < 64:return text[:budget]
    separator = '\n[omitted]\n'
    usable = max(1, budget - 4 * len(separator))
    edge = min(1000, usable // 5)
    window = max(1, (usable - 2 * edge) // 3)
    query = set(tokens(question)) - STOP
    intervals = [(0, edge), (len(text)-edge, len(text))]
    ranked = []
    for start in range(edge, max(edge, len(text)-edge), max(1, window//2)):
        end = min(start+window, len(text)-edge)
        found = set(tokens(text[start:end])) & query
        ranked.append((len(found), start, end))
    for score, start, end in sorted(ranked, key=lambda x:(-x[0], x[1])):
        if len(intervals) >= 5:break
        if score and all(end <= a or start >= b for a,b in intervals):
            intervals.append((start,end))
    return separator.join(text[a:b] for a,b in sorted(intervals))


class EvidenceRetriever:
    def __init__(self, registry):
        self.registry = registry
        self.index = BM25(registry)
        # Text mentions are retrieval hints only, not publisher verification.
        self.source_ids = {source: {d for d,doc in registry.docs.items()
                          if source.lower() in doc['indexed_text'].lower()}
                           for source in SOURCES}

    def retrieve(self, row, settings):
        question = row['question']
        limit = int(settings.get('candidate_limit',16))
        pool = max(limit, int(settings.get('retrieval_pool_size',60)))
        per_source = max(1, int(settings.get('source_candidate_limit',4)))
        sources = [s for s in SOURCES if s.lower() in question.lower()]
        dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', question)
        global_rank = self.index.retrieve(question,pool)
        selected = []
        def add(ident):
            if ident in self.registry.docs and ident not in selected and len(selected)<limit:
                selected.append(ident)
        groups = [self.index.retrieve(question,per_source,self.source_ids[s]) for s in sources]
        for i in range(per_source):
            for group in groups:
                if i<len(group):add(group[i]['doc_id'])
        # Reserve slots for clauses/quoted phrases before filling global ranking.
        fragments = re.findall(r'"([^"\n]{4,})"',question)
        fragments += [q.strip() for q in re.split(r'\band\b|;|\?',question,flags=re.I) if len(q.strip())>15]
        for fragment in fragments[:6]:
            for hit in self.index.retrieve(fragment,2):add(hit['doc_id'])
        for hit in global_rank:add(hit['doc_id'])
        for hit in row.get('candidates',[]):add(hit['doc_id'])
        budget = int(settings.get('document_char_limit',8000))
        total = int(settings.get('total_document_char_limit',96000))
        if selected:budget = min(budget,total//len(selected))
        if budget<64:raise ValueError('document/total character budget too small')
        documents = {d:{'doc_id':d,'title':self.registry.docs[d]['title'],
                       'text':excerpt(self.registry.docs[d]['text'],question,budget)} for d in selected}
        diagnostics = {'retrieval_version':VERSION,'source_hints':sources,'date_hints':dates,
                       'source_hints_are_not_verified_metadata':True,
                       'candidate_doc_ids':selected,'supplied_text_characters':sum(len(d['text']) for d in documents.values()),
                       'truncated_doc_ids':[d for d in selected if len(self.registry.docs[d]['text'])>budget]}
        return documents, diagnostics
