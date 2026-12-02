"""Step 1: extract documents once and reuse the saved raw responses for repair."""
import hashlib
import json
import pathlib
import re
import tempfile
import time

from .config import rpath
from .data import doc_to_prompt_text, load_split, sentences
from .llm import make_backend
from .schema import entity_types_prompt_block, load_schema, relations_prompt_block


def build_system_prompt(cfg, schema):
    text = rpath(cfg, cfg["extractor"]["prompt_file"]).read_text(encoding="utf-8")
    return (text.replace("{{RELATIONS}}", relations_prompt_block(schema))
                .replace("{{ENTITY_TYPES}}", entity_types_prompt_block(schema)))


def output_schema(cfg, schema):
    ecfg = cfg["extractor"]
    etype = {"type": "string"}
    if ecfg.get("constrain_entity_types", True):
        etype["enum"] = schema["entity_types"]
    rel = {"type": "string"}
    if ecfg.get("constrain_relation_enum", False):
        rel["enum"] = sorted(schema["relations"])
    triple = {"head": {"type": "string"}, "relation": rel, "tail": {"type": "string"}}
    if ecfg.get("evidence_ids"):
        triple["evidence_ids"] = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2}
    else:
        triple.update(sent_id={"type": "integer"}, quote={"type": "string"})
    return {"type": "object", "required": ["entities", "triples"], "properties": {
        "entities": {"type": "array", "items": {"type": "object",
                     "required": ["id", "name", "type", "mentions"],
                     "properties": {"id": {"type": "string"}, "name": {"type": "string"}, "type": etype,
                                    "mentions": {"type": "array", "items": {"type": "string"}}}}},
        "triples": {"type": "array", "items": {"type": "object",
                    "required": list(triple), "properties": triple}}}}


def relation_groups(cfg, schema):
    """Partition the active ranked schema into balanced, disjoint groups."""
    count = cfg["extractor"].get("relation_groups", 1)
    if type(count) is int and count == 1:
        return [schema]
    if type(count) is not int or not 1 <= count <= len(schema["relations"]):
        raise ValueError("relation_groups must be between 1 and the number of schema relations.")
    relations = list(schema["relations"].items())
    return [dict(schema, relations=dict(relations[i::count])) for i in range(count)]


def fingerprint(cfg, schema, split=None):
    ecfg = cfg["extractor"]
    settings = {k: ecfg.get(k) for k in (
        "backend", "host", "model", "temperature", "seed", "max_tokens", "num_ctx",
        "constrain_relation_enum", "constrain_entity_types",
    )}
    if ecfg.get("relation_groups", 1) != 1:
        settings["relation_groups"] = [list(group["relations"]) for group in relation_groups(cfg, schema)]
    blob = json.dumps({"split": split, "prompt": build_system_prompt(cfg, schema), "schema": output_schema(cfg, schema),
                       "settings": settings}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def _decode_array(text, start):
    decoder = json.JSONDecoder()
    items = []
    i = start + 1
    while i < len(text):
        while i < len(text) and (text[i].isspace() or text[i] == ","):
            i += 1
        if i >= len(text):
            return items, False, i
        if text[i] == "]":
            return items, True, i + 1
        try:
            item, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            return items, False, i
        items.append(item)
        i = end
    return items, False, i


def _recover_truncated_extraction(text):
    """Recover complete triples only when the entity array was fully emitted."""
    entity_match = re.match(r'\s*\{\s*"entities"\s*:\s*\[', text)
    if not entity_match:
        return None
    entities, entities_complete, entity_end = _decode_array(text, entity_match.end() - 1)
    if not entities_complete:
        return None
    triple_match = re.match(r'\s*,\s*"triples"\s*:\s*\[', text[entity_end:])
    if not triple_match:
        return None
    triple_start = entity_end + triple_match.end() - 1
    triples, triples_complete, _ = _decode_array(text, triple_start)
    triples = [t for t in triples if isinstance(t, dict) and
               all(k in t for k in ("head", "relation", "tail"))]
    if not triples and not triples_complete:
        return None
    return {"entities": entities, "triples": triples}


def parse_extraction(text, *, source_sentences=None):
    """Return (parsed|None, error|None, n_malformed). Malformed triples/entities are dropped and
    counted (reported by `pilot-report`); they are not part of the raw graph."""
    t = _FENCE.sub("", (text or "").strip())
    obj = None
    try:
        obj = json.loads(t)
    except Exception:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            try:
                obj = json.loads(t[a:b + 1])
            except Exception:
                obj = None
    partial = False
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list) \
            or not isinstance(obj.get("triples"), list):
        obj = _recover_truncated_extraction(t)
        if obj is None:
            return None, "invalid_json_or_shape", 0
        partial = True
    bad = 0
    ents, seen = [], set()
    for e in obj["entities"]:
        if not isinstance(e, dict) or "id" not in e or str(e["id"]) in seen:
            bad += 1
            continue
        seen.add(str(e["id"]))
        ments = e.get("mentions", [])
        ments = list(dict.fromkeys(str(m) for m in ments)) if isinstance(ments, list) else []
        ents.append({"id": str(e["id"]), "name": str(e.get("name", "")),
                     "type": str(e.get("type", "")).strip().upper(), "mentions": ments})
    trips = []
    for t_ in obj["triples"]:
        if not isinstance(t_, dict) or not all(k in t_ for k in ("head", "relation", "tail")):
            bad += 1
            continue
        sid = t_.get("sent_id")
        sid = sid if isinstance(sid, int) and not isinstance(sid, bool) else None
        triple = {"head": str(t_["head"]), "relation": str(t_["relation"]).strip(),
                  "tail": str(t_["tail"]), "sent_id": sid, "quote": str(t_.get("quote", ""))}
        if source_sentences is not None:
            ids = t_.get("evidence_ids")
            if (isinstance(ids, list) and 1 <= len(ids) <= 2
                    and all(type(i) is int and 0 <= i < len(source_sentences)
                            and source_sentences[i].strip() for i in ids)):
                ids = list(dict.fromkeys(ids))
                triple.update(evidence_ids=ids, sent_id=ids[0], quote="\n".join(source_sentences[i] for i in ids))
            else:
                # Missing evidence does not remove a factual prediction from raw evaluation.
                triple.update(evidence_ids=[], sent_id=None, quote="")
        trips.append(triple)
    return {"entities": ents, "triples": trips}, "partial_json_recovered" if partial else None, bad


def attach_ids(doc_id, parsed):
    for k, t in enumerate(parsed["triples"]):
        t["raw_id"] = f"{doc_id}:{k}"
    return parsed


def load_raw(path):
    """doc_id -> record with record['parsed'] (or None) and record['malformed']."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            parsed, err, bad = parse_extraction(r.get("raw"), source_sentences=r.get("source_sentences"))
            if parsed is not None:
                attach_ids(r["doc_id"], parsed)
            r["parsed"] = parsed
            r["parse_error"] = r.get("group_parse_error") or err or r.get("error")
            r["malformed"] = r.get("group_malformed", bad)
            out[r["doc_id"]] = r
    return out


def export_triples(raw_path, records=None):
    """Write one directly readable graph record per document beside the response cache."""
    raw_path = pathlib.Path(raw_path)
    if records is None:
        records = load_raw(raw_path)
    target = raw_path.with_suffix('.triples.jsonl')
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = pathlib.Path(directory) / target.name
        with staged.open('w', encoding='utf-8', newline='\n') as stream:
            for doc_id, record in sorted(records.items()):
                graph = record['parsed']
                row = {
                    'doc_id': doc_id, 'title': record.get('title'), 'split': record['split'],
                    'parse_status': ('failed' if graph is None else
                                     'recovered' if record.get('parse_error') else 'normal'),
                    **(graph if graph is not None else {'entities': [], 'triples': []}),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        staged.replace(target)
    return target


def validate_test_raw(cfg, raw, schema, docs):
    """Prevent evaluation of an incomplete or foreign extraction as the frozen TEST run."""
    expected = fingerprint(cfg, schema, 'test')
    if set(raw) != set(range(len(docs))):
        raise ValueError('TEST evaluation requires one cached record for every TEST document')
    for doc_id, record in raw.items():
        if record.get('split') != 'test' or record.get('fingerprint') != expected:
            raise ValueError(f'TEST raw record {doc_id} has a different split or extractor fingerprint')


def request_extraction(cfg, backend, system, user, output, doc, schema):
    error = "request_failed: no attempts configured"
    for attempt in range(cfg["extractor"].get("retries", 2) + 1):
        try:
            # Only the test-only mock can read gold from meta.
            response = backend.generate(system, user, output, meta={"kind": "extract", "doc": doc, "schema": schema})
            return dict(raw=response["text"], usage=response["usage"], latency=response["latency"], error=None)
        except Exception as exc:
            error = f"request_failed: {type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return dict(raw=None, usage=None, latency=None, error=error)


def merge_group_responses(responses, source_sentences):
    entities, triples = [], []
    malformed, parsed_count, recovered, stray = 0, 0, False, 0
    for index, response in enumerate(responses, 1):
        parsed, parse_error, bad = parse_extraction(response["raw"], source_sentences=source_sentences)
        malformed += bad
        if parsed is None:
            continue
        parsed_count += 1
        recovered |= bool(parse_error)
        prefix = f"g{index}:"
        entities.extend(dict(e, id=prefix + e["id"]) for e in parsed["entities"])
        allowed = set(response["relations"])
        for triple in parsed["triples"]:
            if triple["relation"] in allowed:
                triples.append(dict(triple, head=prefix + triple["head"], tail=prefix + triple["tail"]))
            else:
                stray += 1
    error = next((response["error"] for response in responses if response["error"]), None)
    usage = {key: sum((response["usage"] or {}).get(key) or 0 for response in responses)
             for key in ("prompt_tokens", "completion_tokens")}
    parse_error = ("invalid_json_or_shape" if not parsed_count else
                   "partial_json_recovered" if recovered or parsed_count < len(responses) else None)
    raw = json.dumps(dict(entities=entities, triples=triples), ensure_ascii=False) if parsed_count else "null"
    return dict(raw=raw, usage=usage, latency=sum(r["latency"] or 0 for r in responses), error=error,
                groups=responses, group_parse_error=parse_error, group_malformed=malformed,
                group_outside_schema=stray)


def run_extract(cfg, split, n, start, out_path, log=print, *, progress=None, allow_unfrozen_test=False, doc_ids=None):
    """Generate raw responses and report completed, requested, and cached document counts."""
    if split == "test" and not allow_unfrozen_test:
        from .freeze import assert_test_frozen
        assert_test_frozen(cfg)
    schema = load_schema(cfg)
    docs = load_split(rpath(cfg, cfg["paths"][split]))
    ids = (list(range(start, len(docs) if n is None else min(len(docs), start + n)))
           if doc_ids is None else sorted(set(doc_ids)))
    if any(type(i) is not int or not 0 <= i < len(docs) for i in ids):
        raise ValueError(f"Invalid document ID for {split}.")
    backend = make_backend(cfg["extractor"])
    requests = [(group, build_system_prompt(cfg, group), output_schema(cfg, group))
                for group in relation_groups(cfg, schema)]
    fp = fingerprint(cfg, schema, split)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("fingerprint") != fp or record.get("split") != split:
                    raise ValueError(
                        f"{out_path} contains records from a different extractor configuration "
                        f"(doc_id={record.get('doc_id')}). Use a new --out path for this run."
                    )
                existing[record["doc_id"]] = record
    done = {i for i, record in existing.items() if not record.get("error") and record.get("raw") is not None}
    todo = [i for i in ids if i not in done]
    cached = len(ids) - len(todo)
    log(f"{len(ids)} docs requested, {cached} already done, {len(todo)} to run "
        f"(model={cfg['extractor']['model']}, fingerprint={fp})")
    if progress:
        progress(cached, len(ids), cached)
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for k, i in enumerate(todo, 1):
            doc = docs[i]
            rec = {"doc_id": i, "title": doc["title"], "split": split, "fingerprint": fp,
                   "model": cfg["extractor"]["model"]}
            if cfg['extractor'].get('evidence_ids'):
                rec['source_sentences'] = sentences(doc)
            user = doc_to_prompt_text(doc)
            if len(requests) == 1:
                group, system, output = requests[0]
                rec.update(request_extraction(cfg, backend, system, user, output, doc, group))
            else:
                previous = {tuple(r["relations"]): r for r in existing.get(i, {}).get("groups", [])
                            if r["raw"] is not None and not r["error"]}
                responses = []
                for group, system, output in requests:
                    relations = list(group["relations"])
                    response = previous.get(tuple(relations))
                    if response is None:
                        response = dict(relations=relations,
                                        **request_extraction(cfg, backend, system, user, output, doc, group))
                    responses.append(response)
                rec.update(merge_group_responses(responses, rec.get("source_sentences")))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if progress:
                progress(cached + k, len(ids), cached)
            elif k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                log(f"  {k}/{len(todo)} done, {el:.0f}s elapsed, ~{el / k * (len(todo) - k):.0f}s left")
    export_triples(out_path)
