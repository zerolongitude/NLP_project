"""Blind100 public-only collector. Keep the entire run directory; never retry a started batch."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
FREEZE = 'data/blind100/freeze.json'
PUBLIC = 'data/blind100/public/questions.json'
PROTOCOL = 'experiments/10_blind100/protocol.json'
PILOT = 'experiments/01_pilot/pilot.py'
BASE = 'runs/05_routing/config.json'
# The old seed study independently pinned the baseline config. Freeze text uses LF.
FREEZE_HASH = '67b903a412c2e9b516a21dca855008286e762437ebedea6747247aa229abbc75'
BASE_HASH = 'd50dd6859b3ef78ad4ae7741bfe1874562d8acf1137c639501eecd3c8d6b833f'
SEEDS = (1847, 2026, 42)
ACTIONS = ('ROUTE', 'P', 'D')
END = 151668
BATCH = 4
TOTAL = 900
FORMAT = 'blind100-vllm-raw-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def normalized(path):
    return path.read_bytes().replace(b'\r\n', b'\n')


def render(questions, pilot):
    """The item passed to the frozen prompt contains only laws and the two terms."""
    require(isinstance(questions, list) and len(questions) == 100, 'Expected 100 public items')
    by_laws = {tuple(pilot.RULES[k] for k in rule): rule for rule in ('C', 'A', 'I', 'AI')}
    tasks = []
    for i, q in enumerate(questions, 101):
        require(type(q) is dict and set(q) == {'id', 'laws', 'lhs', 'rhs'}, 'Non-public item schema')
        require(type(q['id']) is int and q['id'] == i, 'Wrong, duplicate or out-of-order public ID')
        require(type(q['laws']) is list and all(type(s) is str for s in q['laws'])
                and tuple(q['laws']) in by_laws, 'Unexpected public laws')
        item = (by_laws[tuple(q['laws'])], q['lhs'], q['rhs'])
        for term in item[1:]:
            pilot.parse(term)
        for a in ACTIONS:
            tasks.append((i, a, pilot.prompt(item, a)))
    return [dict(id=i, base_seed=s, action=a, seed=s + 3*i + ACTIONS.index(a),
                 messages=[dict(role='user', content=text)]) for s in SEEDS for i, a, text in tasks]


def prepare():
    # Never traverse the manifest (it also lists non-public files).
    files = {k: normalized(ROOT/k) for k in (FREEZE, PUBLIC, PROTOCOL, PILOT, BASE)}
    hashes = {k: digest(v) for k, v in files.items()}
    require(hashes[FREEZE] == FREEZE_HASH and hashes[BASE] == BASE_HASH, 'Manifest or baseline drift')
    expected = json.loads(files[FREEZE])['sha256']
    require(all(hashes[k] == expected[k] for k in (PUBLIC, PROTOCOL, PILOT)), 'Frozen public input drift')
    old = json.loads(files[BASE])
    spec = {k: old['protocol'][k] for k in ('model', 'seed', 'sampling', 'limit', 'enable_thinking',
                                             'batch', 'context', 'dtype', 'gpu_memory_utilization')}
    p = json.loads(files[PROTOCOL])['collection_for_a_future_run']
    require(p['base_seeds'] == list(SEEDS) and p['actions_in_seed_offset_order'] == list(ACTIONS)
            and p['expected_independent_requests'] == TOTAL and spec['batch'] == BATCH
            and p['per_call_max_output_tokens'] == spec['limit'] and spec['enable_thinking']
            and all(p[k] == spec['sampling'][k] for k in ('temperature', 'top_k', 'top_p')),
            'Incompatible frozen protocols')
    # Execute the verified source bytes, not a potentially stale bytecode cache.
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location('blind100_pilot', ROOT/PILOT))
    exec(compile(files[PILOT], str(ROOT/PILOT), 'exec'), module.__dict__)
    questions = json.loads(files[PUBLIC])
    plan = render(questions, module)
    binding = dict(format=FORMAT, source_hashes=hashes, collector_sha256=digest(normalized(Path(__file__))),
                   requests=TOTAL, plan_sha256=digest(encoded(plan)), engine=spec)
    return questions, plan, binding, old['environment']


def model_identity(folder, expected):
    """05 recorded metadata hashes and shard sizes, not historical shard content hashes."""
    require(folder.is_dir(), 'Missing local model directory')
    meta = {n: file_digest(folder/n) for n in expected['metadata']}
    require(meta == expected['metadata'], 'Model/tokenizer metadata differs from stage 05')
    index = json.loads((folder/'model.safetensors.index.json').read_bytes())['weight_map']
    shards = expected['shards']
    require(set(index.values()) == set(shards) == {p.name for p in folder.glob('*.safetensors')},
            'Local shard inventory differs from stage 05')
    hashes = {}
    for name, size in shards.items():
        path = folder/name
        require(path.stat().st_size == size, 'Incomplete model shard: ' + name)
        with path.open('rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            require(0 < n < min(size, 100_000_000), 'Invalid safetensors header')
            header = json.loads(f.read(n))
        header.pop('__metadata__', None)
        require(set(header) == {k for k, v in index.items() if v == name}, 'Shard/index tensor mismatch')
        spans = sorted(v['data_offsets'] for v in header.values())
        last = 0
        for start, end in spans:
            require(start == last and start <= end, 'Invalid tensor offsets')
            last = end
        require(8 + n + last == size, 'Invalid shard extent')
        hashes[name] = file_digest(path)
    return hashes


def close_position(ids):
    return len(ids) - ids[::-1].index(END) if END in ids else None


def record(req, output, tok, expected_prompt):
    require(len(output.outputs) == 1 and list(output.prompt_token_ids) == expected_prompt,
            'Engine prompt or number of completions differs')
    answer = output.outputs[0]
    ids = list(answer.token_ids)
    pos = close_position(ids)
    return dict(**req, raw=tok.decode(ids[pos:], skip_special_tokens=True).strip() if pos else '',
                input_tokens=len(expected_prompt), output_tokens=len(ids), output_token_ids=ids,
                tokens_through_end=pos, closed=pos is not None, finish=answer.finish_reason)


def valid_row(row, req, limit):
    fields = {'raw', 'input_tokens', 'output_tokens', 'output_token_ids', 'tokens_through_end', 'closed', 'finish'}
    require(set(row) == set(req) | fields and all(encoded(row[k]) == encoded(v) for k, v in req.items()),
            'Wrong request identity, order, seed or prompt')
    ids = row['output_token_ids']
    require(isinstance(ids, list) and type(row['output_tokens']) is int
            and 0 < len(ids) == row['output_tokens'] <= limit and all(type(t) is int and t >= 0 for t in ids)
            and type(row['input_tokens']) is int and 0 < row['input_tokens'] <= 1024, 'Bad token usage')
    pos = close_position(ids)
    require(row['closed'] is (pos is not None) and encoded(row['tokens_through_end']) == encoded(pos)
            and row['finish'] in ('stop', 'length') and type(row['raw']) is str
            and (pos is not None or row['raw'] == ''), 'Invalid thinking boundary or response')


def engine(folder, plan, binding, reference):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
    try:
        import torch
        require(torch.cuda.is_available(), 'CUDA is unavailable; no collection started')
        import transformers
        import vllm
    except ImportError as e:
        raise ValueError('A local CUDA/vLLM installation is required: ' + str(e)) from e
    env = dict(gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0], torch=str(torch.__version__),
               transformers=transformers.__version__, vllm=vllm.__version__, weights=reference['weights'])
    require(env == reference, 'GPU or software versions differ from stage 05')
    shards = model_identity(folder, reference['weights'])
    s = binding['engine']
    llm = vllm.LLM(model=str(folder), tokenizer=str(folder), trust_remote_code=False, load_format='safetensors',
                   dtype=s['dtype'], seed=s['seed'], gpu_memory_utilization=s['gpu_memory_utilization'],
                   max_model_len=s['context'], max_num_seqs=s['batch'], generation_config='vllm')
    tok = llm.get_tokenizer()
    require(tok.encode('</think>', add_special_tokens=False) == [END], 'Unexpected thinking marker')
    # Some HF loaders honor an external chat_template.jinja instead of tokenizer_config.json.
    original_template = json.loads((folder/'tokenizer_config.json').read_bytes())['chat_template']
    require(tok.chat_template == original_template, 'Effective chat template differs from stage 05')
    prompt_ids = {q['messages'][0]['content']: None for q in plan}
    for text in prompt_ids:
        ids = list(tok.apply_chat_template([dict(role='user', content=text)], tokenize=True,
                        add_generation_prompt=True, enable_thinking=True))
        require(0 < len(ids) <= 1024, 'Prompt exceeds original input allowance')
        prompt_ids[text] = ids
    cfg = dict(protocol=binding, environment=env, shard_sha256=shards,
               tokenized_plan_sha256=digest(encoded([prompt_ids[q['messages'][0]['content']] for q in plan])))

    def generate(batch):
        params = [vllm.SamplingParams(**s['sampling'], max_tokens=s['limit'], seed=q['seed']) for q in batch]
        outputs = llm.chat([q['messages'] for q in batch], sampling_params=params, use_tqdm=False,
                           chat_template_kwargs={'enable_thinking': True})
        return [record(q, out, tok, prompt_ids[q['messages'][0]['content']])
                for q, out in zip(batch, outputs, strict=True)]
    return cfg, generate


def put(path, data):
    # Exclusive writes never replace an existing commit or silently repair a partial write.
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def object_file(folder, name):
    p = folder/name
    require(p.is_file() and not p.is_symlink(), 'Missing/non-regular run object: ' + name)
    return p.read_bytes()


def valid_config(cfg, binding, reference):
    require(set(cfg) == {'protocol', 'environment', 'shard_sha256', 'tokenized_plan_sha256'}
            and cfg['protocol'] == binding and cfg['environment'] == reference, 'Run configuration drift')
    shards = cfg['shard_sha256']
    require(type(shards) is dict and set(shards) == set(reference['weights']['shards'])
            and all(type(s) is str and re.fullmatch('[0-9a-f]{64}', s)
                    for s in [*shards.values(), cfg['tokenized_plan_sha256']]), 'Missing checkpoint/tokenizer hashes')


def batch_names(j):
    return f'{j:03d}.started', f'{j:03d}.jsonl', f'{j:03d}.sha256'


def inspect(folder, plan, binding, reference, *, complete=False):
    """Validate immutable commits; a started-but-uncommitted batch must never be rerolled."""
    data = object_file(folder, 'config.json')
    cfg = json.loads(data)
    valid_config(cfg, binding, reference)
    require(data == encoded(cfg), 'Config bytes are not canonical')
    config_hash = digest(data)
    log = hashlib.sha256()
    names = {p.name for p in folder.iterdir()}
    expected = {'config.json'} | ({'seal.json'} if 'seal.json' in names else set())
    rows = []
    for i in range(0, len(plan), BATCH):
        started, chunk, receipt = batch_names(i//BATCH)
        if started not in names:
            break
        expected.update((started, chunk, receipt))
        require(object_file(folder, started) == encoded(dict(config=config_hash, first=i)), 'Start marker drift')
        raw = object_file(folder, chunk)
        require(object_file(folder, receipt) == encoded(digest(raw)), 'Committed batch digest mismatch')
        batch = [json.loads(line) for line in raw.splitlines()]
        require(len(batch) == BATCH and raw == b''.join(map(encoded, batch)), 'Incomplete or changed batch')
        for row, req in zip(batch, plan[i:i+BATCH], strict=True):
            valid_row(row, req, binding['engine']['limit'])
        rows.extend(batch)
        log.update(raw)
    require(names == expected, 'Unexpected run contents or gaps in committed batches')
    if complete:
        require(len(rows) == len(plan) == TOTAL, f'Incomplete collection: {len(rows)}/{TOTAL}')
    seal = dict(format=FORMAT, records=len(rows), plan_sha256=binding['plan_sha256'],
                config_sha256=config_hash, log_sha256=log.hexdigest())
    return cfg, rows, seal


def run(folder, model_dir):
    _, plan, binding, reference = prepare()
    require(not (folder/'seal.json').exists(), 'Already sealed; no further collection')
    existing = folder.is_dir() and any(folder.iterdir())
    old, rows = None, []
    if existing:
        old, rows, _ = inspect(folder, plan, binding, reference)
        if len(rows) == TOTAL:
            print(f'{TOTAL}/{TOTAL} committed; run seal before opening any key.')
            return
    cfg, generate = engine(model_dir.resolve(strict=True), plan, binding, reference)
    valid_config(cfg, binding, reference)
    if existing:
        require(cfg == old, 'Runtime, checkpoint or tokenized prompts changed on resume')
    else:
        folder.mkdir(parents=True, exist_ok=True)
        put(folder/'config.json', encoded(cfg))
    config_hash = digest(encoded(cfg))
    for i in range(len(rows), TOTAL, BATCH):
        started, chunk, receipt = batch_names(i//BATCH)
        batch = plan[i:i+BATCH]
        put(folder/started, encoded(dict(config=config_hash, first=i)))
        new = generate(batch)
        for row, req in zip(new, batch, strict=True):
            valid_row(row, req, binding['engine']['limit'])
        data = b''.join(map(encoded, new))
        put(folder/chunk, data)
        put(folder/receipt, encoded(digest(data)))
        print(f'Committed {i+BATCH}/{TOTAL}', flush=True)


def seal_run(folder):
    _, plan, binding, reference = prepare()
    _, _, seal = inspect(folder, plan, binding, reference, complete=True)
    path = folder/'seal.json'
    if path.exists():
        require(object_file(folder, path.name) == encoded(seal), 'Existing seal does not match; never replace it')
    else:
        put(path, encoded(seal))
    return seal


def load_sealed(run_dir: Path):
    folder = Path(run_dir)
    stamp = object_file(folder, 'seal.json')
    questions, plan, binding, reference = prepare()
    _, rows, seal = inspect(folder, plan, binding, reference, complete=True)
    require(stamp == encoded(seal), 'Seal mismatch; refusing to score')
    return questions, rows, seal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='cmd', required=True)
    subs.add_parser('plan')
    r = subs.add_parser('run')
    r.add_argument('--model-dir', required=True, type=Path)
    for sub in (r, subs.add_parser('seal')):
        sub.add_argument('--run-dir', required=True, type=Path)
    args = cli.parse_args()
    if args.cmd == 'plan':
        questions, plan, binding, _ = prepare()
        print(f'{len(questions)} public Q101-200; {list(SEEDS)} x 100 x {list(ACTIONS)} = {len(plan)} requests')
        print('plan_sha256:', binding['plan_sha256'])
    elif args.cmd == 'run':
        run(args.run_dir, args.model_dir)
    else:
        print(encoded(seal_run(args.run_dir)).decode().strip())


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit('Collection refused: ' + str(exc))
