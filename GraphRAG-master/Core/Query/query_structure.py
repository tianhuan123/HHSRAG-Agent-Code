"""Conservative question-only decomposition; no dataset labels or gold evidence."""
import re

def comparison_pair(question):
    q=str(question).strip().rstrip('?. ')
    # Explicit trailing alternatives keep relational prefixes out of entity names.
    if ',' in q and re.search(r"\bor\b",q,re.I):
        tail=q.split(',',1)[1].strip()
        pair=re.split(r"\s+or\s+",tail,maxsplit=1,flags=re.I)
        if len(pair)==2 and all(pair):return pair
    m=re.search(r"\bbetween\s+(.+?)\s+and\s+(.+)$",q,re.I)
    if m:return [m.group(1).strip(),m.group(2).strip()]
    return []

def relation_chain(question):
    q=str(question).strip().rstrip('?. ')
    if re.search(r"\b(?:sibling|brother|sister|father|mother|son|daughter)-in-law\b",q,re.I):
        m=re.search(r"\bof\s+(.+)$",q,re.I)
        relation=re.search(r"\b(sibling|brother|sister|father|mother|son|daughter)-in-law\b",q,re.I).group(1).lower()
        rules={
            'sibling':'the spouse of a sibling, or a sibling of a spouse',
            'brother':'a male spouse of a sibling, or a male sibling of a spouse',
            'sister':'a female spouse of a sibling, or a female sibling of a spouse',
            'father':'the father of a spouse',
            'mother':'the mother of a spouse',
            'son':'the male spouse of a child',
            'daughter':'the female spouse of a child',
        }
        return {'kind':'kinship_chain','subject':m.group(1).strip() if m else '',
                'relation':relation+'-in-law',
                'instruction':'The requested relation means '+rules[relation]+'. '
                'Use explicit family and marriage links from the evidence and compose them across documents. '
                'His/her queen or consort can establish a spouse in a royal biography when the text identifies the person as that ruler\'s queen or consort; do not assume marriage from an unrelated title. '
                'An ordinary sibling alone is not an in-law. A chain of supported links is sufficient even when the final in-law label is not stated verbatim. '
                'Do not infer a missing link, gender or identity; preserve relationship direction and abstain when the required chain is absent or ambiguous.'}

    # Possessive and "of" forms of two-generation questions.
    grand=re.search(r"\b(paternal|maternal)\s+(grandfather|grandmother)\b",q,re.I)
    if grand:
        subject=re.search(r"^who\s+is\s+(.+?)[’']s\s+(?:paternal|maternal)\s+grand(?:father|mother)$",q,re.I)
        if not subject:
            subject=re.search(r"\b(?:paternal|maternal)\s+grand(?:father|mother)\s+of\s+(.+)$",q,re.I)
        if subject:
            steps=['father' if grand.group(1).lower()=='paternal' else 'mother',
                   'father' if grand.group(2).lower()=='grandfather' else 'mother']
            return {'kind':'composed_relation','subject':subject.group(1).strip(),'steps':steps,
                    'instruction':'Resolve exactly two directed parent links: starting person -> '+steps[0]+' -> that person’s '+steps[1]+'. Return the second-hop person, never the first-hop parent. Distinguish namesakes and generations. Each link must be explicit in the supplied evidence; cite evidence for both links. If a link is missing or ambiguous, abstain.'}
    work=re.search(r"^where\s+(?:does|did)\s+(.+?)[’']s\s+(mother|father|spouse|wife|husband)\s+work(?:\s+at)?$",q,re.I)
    if work:
        return {'kind':'composed_relation','subject':work.group(1).strip(),
                'steps':[work.group(2).lower(),'workplace'],
                'instruction':'First resolve the requested relative of the starting person from an explicit family link, including an explicitly stated adoptive link when the question does not distinguish biological parentage. Then find that relative’s supported employer or workplace. A professional contract or signing with an organization can support a historical workplace; a current employer requires current evidence. Do not infer an employer from an unrelated film credit. Return the organization, not the relative. Cite evidence for both links; abstain if either is absent or ambiguous.'}

    m=re.search(r"\b(?:director|author|writer|spouse|father|mother|brother|sister)\s+of\s+(?:the\s+)?(?:film\s+|movie\s+|book\s+)?(.+)$",q,re.I)
    if m:
        subject=re.sub(r'\s+(?:work(?:\s+at)?|born|die|died)$','',m.group(1).strip(),flags=re.I).strip()
        return {'kind':'composed_relation','subject':subject,
                'instruction':'Resolve the intermediate entity first, then its requested attribute. Do not substitute the attribute of the starting entity.'}
    return {}

def bridge_queries(question,records,limit=4):
    """Extract bounded named bridge queries from retrieved source text only."""
    out=[]
    for r in records:
        text=str(r.get('text') or r.get('chunk_text') or r.get('content') or '')
        # A period in a one-letter initial is part of the name, whereas a
        # sentence-final period after a surname is outside the name.
        token=r"(?:[A-ZÀ-ÖØ-Þ]\.|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’-]*)"
        name=token+r"(?:\s+(?:(?:de|van|von|da|del)\s+)?"+token+r"){0,5}"
        patterns=[r'\b(?:directed(?:,\s*(?:co-produced|produced)\s+and\s+scripted)?|written)\s+by\s+('+name+r')',
                  r'\b(?:brother|sister|wife|husband)\s+('+name+r')']
        for pat in patterns:
            for m in re.finditer(pat,text):
                name=m.group(1).strip(' .,;')
                if len(name)>3 and name not in out:out.append(name)
    return out[:limit]
