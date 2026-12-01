"""Sample and score evidence for raw predictions from a TRAIN prompt comparison."""

import csv
import hashlib
import json
import random

from . import workflow as w
from .data import sentences
from .pipeline import DocRun
from .repair import find_quote
from .schema import load_schema

SAMPLE_PER_PROMPT = 15
LABEL_FIELDS = ('fact_correct', 'quote_supports_relation')
LABELS = {'yes', 'no', 'uncertain'}


def raw_claims(cfg, records, docs):
    schema = load_schema(cfg)
    claims, quotes_found = [], 0
    for doc_id, record in sorted(records.items()):
        doc = docs[doc_id]
        graph = DocRun(doc, record['parsed'], schema, cfg)
        document = '\n'.join(sentences(doc))
        triples = {triple['raw_id']: triple for triple in graph.triples}
        for edge in graph.run(0, 0, 0)['edges']:
            source = triples[edge['src'][0]]
            quote = source['quote']
            if 'evidence_ids' in source:
                exists = bool(source['evidence_ids'])
            else:
                sentence, _ = find_quote(quote, graph.sent_norms, graph.doc_norm, source['sent_id'])
                exists = sentence is not None
            quotes_found += exists
            head = graph.ent_by_id.get(source['head'])
            tail = graph.ent_by_id.get(source['tail'])
            relation = schema['relations'].get(edge['rel'], {})
            claims.append(dict(doc_id=doc_id, title=doc['title'],
                               head=head['name'] if head else f"[undeclared entity {source['head']}]",
                               relation=edge['rel'], relation_description=relation.get('description', ''),
                               tail=tail['name'] if tail else f"[undeclared entity {source['tail']}]",
                               quote=quote, document=document))
    return claims, quotes_found


def review_citations(report, claims, n_docs, *, variant_field='prompt'):
    sample, by_prompt = {}, {}
    rng = random.Random(123)
    for prompt, population in claims.items():
        ids = by_prompt[prompt] = []
        for row in rng.sample(population, min(SAMPLE_PER_PROMPT, len(population))):
            item = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
            ids.append(item)
            sample[item] = dict(item_id=item, **row, fact_correct='', quote_supports_relation='', notes='')
    if not sample:
        print('No raw claims to review.')
        return

    w.save_input(report / 'citation_key.json', json.dumps(by_prompt, indent=2).encode())
    sheet = report / 'citation_labels.csv'
    if not sheet.exists():
        rows = list(sample.values())
        rng.shuffle(rows)
        w.write_csv(sheet, rows)

    with sheet.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    labels = {row['item_id']: tuple((row.get(field) or '').strip().lower() for field in LABEL_FIELDS)
              for row in rows}
    if len(rows) != len(sample) or labels.keys() != sample.keys():
        raise ValueError(f'{sheet} no longer contains the original audit items.')
    if any(value and value not in LABELS for pair in labels.values() for value in pair):
        raise ValueError(f'Use yes, no or uncertain in {sheet}.')
    pending = sum('' in pair for pair in labels.values())
    if pending:
        print(f'Fill the two labels in {sheet} ({pending} rows pending), then repeat this command.')
        return

    summary = []
    for prompt, ids in by_prompt.items():
        reviewed = [labels[item] for item in ids]
        correct = sum(fact == 'yes' for fact, _ in reviewed)
        supported = sum(quote == 'yes' for _, quote in reviewed)
        both = reviewed.count(('yes', 'yes'))
        n = len(reviewed)
        predictions = len(claims[prompt])
        summary.append(dict(**{variant_field: prompt}, raw_predictions=predictions, audited=n, facts_correct=correct,
                            quotes_supporting=supported, correct_and_supported=both,
                            uncertain=sum('uncertain' in pair for pair in reviewed),
                            quote_support_among_correct=both / correct if correct else None,
                            estimated_correct_supported_per_doc=predictions * both / n / n_docs if n else 0))
    w.write_csv(report / 'citation_summary.csv', summary)
    print('Citation audit:', report / 'citation_summary.csv')
