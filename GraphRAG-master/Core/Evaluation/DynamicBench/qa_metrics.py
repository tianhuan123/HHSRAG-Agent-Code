"""Answer EM/F1, fractions [0,1], using official English normalization conventions."""
import re
import string
from collections import Counter


def normalize_answer(text):
    text = str(text).lower()
    text = ''.join(c for c in text if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def score_answer(prediction, gold_answers, dataset):
    if isinstance(gold_answers, str):
        gold_answers = [gold_answers]
    if not gold_answers:
        raise ValueError('gold_answers must not be empty')
    pred = normalize_answer(prediction)
    best_em = best_f1 = 0.0
    for answer in gold_answers:
        gold = normalize_answer(answer)
        em = float(pred == gold)
        pt, gt = pred.split(), gold.split()
        # HotpotQA yes/no/noanswer follows official special-answer handling.
        if dataset == 'HotpotQA' and (pred in ('yes', 'no', 'noanswer') or gold in ('yes', 'no', 'noanswer')) and pred != gold:
            f1 = 0.0
        elif not pt or not gt:
            f1 = float(pt == gt)
        else:
            common = sum((Counter(pt) & Counter(gt)).values())
            f1 = 2 * common / (len(pt) + len(gt)) if common else 0.0
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return {'em': best_em, 'f1': best_f1}
