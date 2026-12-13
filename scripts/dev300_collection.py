"""Dev-300 compatible preparation, reference audit and batched vLLM collection.

All heavy imports are lazy. No generation on import. Gold stays in preparation.
"""
import hashlib
import json
from pathlib import Path
import random

MODEL = 'Qwen/Qwen3-14B'
REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'
DATA_REVISION = '21a5633873b6a120296cce3e2df9d5550074f4a3'
MATH500_REVISION = '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be'
PROMPT_SHA = 'e4a2d7a99940ae29e7e801f03c455946eac5c77689e745ab0631130aa72ffaa4'
REFERENCE_SHA = {
    'problems.jsonl': '62cf82c5446ee0bc95df77cbfbbe8aa4ba5d26ef87c00e91dc201be7f31c15d9',
    'problems_nogold.jsonl': 'a64c2076f68e3c6621fb9ebce32b30ee216a509bb12a5ecd08dab3b975560d02',
    'states_dev300_b4096.jsonl': '3f4ffb9b10ba7e43c9fb30d221171f02c1d1f65acad0a2be453dccde0324d677',
}
STATE_KEYS = {'state_id', 'problem_id', 'question', 'prompt_ids', 'prefix_ids',
              'total_budget', 'spent_tokens', 'model_name', 'model_revision', 'enable_thinking', 'source'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def write_rows(path, rows):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    temp.replace(path)


def render(tokenizer, template, question):
    chat = tokenizer.apply_chat_template([{'role': 'user', 'content': template.format(question=question).strip()}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return list(tokenizer(chat, add_special_tokens=False)['input_ids'])


def state_id(prompt, prefix, spent):
    return hashlib.sha256(json.dumps([prompt, prefix, 4096, spent], separators=(',', ':')).encode()).hexdigest()


def audit_reference(reference, tokenizer, template, train=None):
    reference = Path(reference)
    if hashlib.sha256(template.encode()).hexdigest() != PROMPT_SHA:
        raise ValueError('Prompt bytes differ from team spec')
    for name, expected in REFERENCE_SHA.items():
        if sha(reference / name) != expected:
            raise ValueError(f'Reference file changed: {name}')
    problems = read_rows(reference / 'problems.jsonl')
    nogold = read_rows(reference / 'problems_nogold.jsonl')
    states = read_rows(reference / 'states_dev300_b4096.jsonl')
    if len(problems) != 300 or len(states) != 657:
        raise ValueError('Reference counts differ')
    if nogold != [{'uid': p['uid'], 'question': p['question']} for p in problems]:
        raise ValueError('Reference nogold differs')
    by_id = {p['uid']: p for p in problems}
    prompts = {p['uid']: render(tokenizer, template, p['question']) for p in problems}
    if len(by_id) != 300:
        raise ValueError('Duplicate reference UIDs')
    for s in states:
        if (set(s) != STATE_KEYS or s['prompt_ids'] != prompts[s['problem_id']]
                or s['question'] != by_id[s['problem_id']]['question']
                or s['prefix_ids'][0] != 151667 or 151668 in s['prefix_ids']
                or len(s['prefix_ids']) != s['spent_tokens']
                or s['total_budget'] != 4096 or s['model_name'] != MODEL
                or s['model_revision'] != REVISION or s['enable_thinking'] is not True
                or s['state_id'] != state_id(s['prompt_ids'], s['prefix_ids'], s['spent_tokens'])):
            raise ValueError(f'Reference state incompatible: {s["state_id"]}')
    if train is not None:
        from bowen_data import clean_dev_gold, last_boxed
        for p in problems:
            _, subject, index = p['uid'].split(':')
            row = train[subject][int(index)]
            boxed = last_boxed(row['solution'])
            if row['problem'] != p['question'] or boxed is None or clean_dev_gold(boxed) != p['gold']:
                raise ValueError(f'Reference gold/source mismatch: {p["uid"]}')
    return {'problems': 300, 'states': 657, 'rendered_problems': 300,
            'prompt_matches': 657, 'state_id_matches': 657,
            'gold_matches': 300 if train is not None else None,
            'gold_check': 'passed' if train is not None else 'not_run',
            'reference_sha256': REFERENCE_SHA}


def prepare(directory, reference, prompt_path, math500_path, history_path, config):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from bowen_data import DEV_SUBJECTS, clean_dev_gold, last_boxed
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    template = Path(prompt_path).read_text()
    train = {s: list(load_dataset('EleutherAI/hendrycks_math', s, split='train', revision=DATA_REVISION))
             for s in DEV_SUBJECTS}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    report = audit_reference(reference, tokenizer, template, train)
    excluded = {r['uid'] for r in read_rows(Path(reference) / 'problems.jsonl')}
    excluded.update(r['problem_id'] for r in read_rows(history_path))
    normalize = lambda s: ' '.join(s.split())
    if sha(math500_path) != '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132':
        raise ValueError('MATH-500 exclusion source changed')
    excluded_text = {normalize(r['problem']) for r in read_rows(math500_path)}
    pool = []
    for subject in sorted(train):
        for index, row in enumerate(train[subject]):
            uid = f'math_train:{subject}:{index}'
            if uid in excluded or normalize(row['problem']) in excluded_text:
                continue
            gold = last_boxed(row['solution'])
            if gold is not None:
                pool.append(dict(uid=uid, question=row['problem'], gold=clean_dev_gold(gold),
                    source='math_train', index=index, source_id=None, level=row.get('level'), subject=subject))
    random.Random(config['selection_seed']).shuffle(pool)
    start, count = config['start_index'], config['num_problems']
    selected = pool[start:start + count]
    if len(selected) != count:
        raise ValueError('Selection exceeds eligible pool')
    public = [{'uid': p['uid'], 'question': p['question']} for p in selected]
    plan = {**config, 'eligible_pool': len(pool), 'excluded_uid_count': len(excluded),
            'reference_audit': report, 'selected_uids': [p['uid'] for p in selected],
            'dataset_revision': DATA_REVISION, 'split': 'train', 'prompt_sha256': PROMPT_SHA,
            'history_sha256': sha(history_path), 'engine': 'vllm',
            'trajectory_seeds': [(config['generation_seed'] + start + i) % 2**32 for i in range(count)]}
    existing = directory / 'selection.json'
    if existing.exists() and json.loads(existing.read_text()) != plan:
        raise ValueError('Selection/provenance changed; cannot resume')
    write_rows(directory / 'problems.jsonl', selected)
    write_rows(directory / 'problems_nogold.jsonl', public)
    write_rows(directory / 'prompts_nogold.jsonl', [dict(p, prompt_ids=render(tokenizer, template, p['question'])) for p in public])
    atomic(existing, plan)
    atomic(directory / 'reference_audit.json', report)
    return plan


def make_states(trajectory, question, prompt, run_name):
    gen = trajectory['gen_ids']
    if not gen or gen[0] != 151667:
        raise ValueError(f'{trajectory["uid"]}: generated prefix does not begin with <think>; stop and report')
    result = []
    for p in (512, 1024, 2048):
        prefix = gen[:p]
        if len(gen) <= p or 151668 in prefix:
            continue
        result.append(dict(state_id=state_id(prompt, prefix, p), problem_id=trajectory['uid'],
            question=question, prompt_ids=prompt, prefix_ids=prefix, total_budget=4096, spent_tokens=p,
            model_name=MODEL, model_revision=REVISION, enable_thinking=True,
            source=dict(kind='pat', file=run_name, uid=trajectory['uid'], j=0,
                        trajectory_seed=trajectory['seed'], position=p)))
    return result


def collect(directory, commit=lambda: None):
    from importlib.metadata import version
    import subprocess
    import sys
    import time
    from vllm import LLM, SamplingParams
    directory = Path(directory)
    plan = json.loads((directory / 'selection.json').read_text())
    public = read_rows(directory / 'prompts_nogold.jsonl')  # No gold is read by generation.
    record_dir = directory / 'records'
    record_dir.mkdir(exist_ok=True)
    environment = {'packages': {k: version(k) for k in ('vllm', 'torch', 'transformers', 'datasets')},
                   'python': sys.version, 'gpu': subprocess.check_output(['nvidia-smi'], text=True)}
    envfile = directory / 'generation_environment.json'
    if envfile.exists() and json.loads(envfile.read_text())['packages'] != environment['packages']:
        raise ValueError('Engine/package versions changed; refusing resume')
    atomic(envfile, environment)
    (directory / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    engine = None
    trajectories, states = [], []

    def save():
        write_rows(directory / 'trajectories.jsonl', trajectories)
        write_rows(directory / 'states_new_b4096.jsonl', states)
        atomic(directory / 'progress.json', {'completed_problems': len(trajectories),
               'requested_problems': len(public), 'states': len(states)})
        commit()

    for begin in range(0, len(public), plan['batch_size']):
        batch = public[begin:begin + plan['batch_size']]
        pending = [(begin+i, p) for i, p in enumerate(batch)
                   if not (record_dir / (hashlib.sha256(p['uid'].encode()).hexdigest()+'.json')).exists()]
        if pending:
            if engine is None:
                engine = LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
                    dtype='bfloat16', quantization=None, tensor_parallel_size=1,
                    max_model_len=max(8192, max(len(p['prompt_ids']) for p in public)+plan['max_tokens']),
                    max_num_seqs=plan['batch_size'], gpu_memory_utilization=0.90,
                    enable_prefix_caching=True, seed=plan['generation_seed'], enforce_eager=True)
            start = time.perf_counter()
            outputs = engine.generate([{'prompt_token_ids': p['prompt_ids']} for _, p in pending],
                [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=plan['max_tokens'],
                    n=1, seed=plan['trajectory_seeds'][i]) for i, _ in pending])
            elapsed = time.perf_counter()-start
            if len(outputs) != len(pending):
                raise ValueError('Engine output count mismatch')
            for (index, p), output in zip(pending, outputs):
                if list(output.prompt_token_ids) != p['prompt_ids'] or len(output.outputs) != 1:
                    raise ValueError('Engine changed prompt tokens or sample count')
                out = output.outputs[0]
                trajectory = dict(uid=p['uid'], j=0, seed=plan['trajectory_seeds'][index],
                    prompt_len=len(p['prompt_ids']), gen_ids=list(out.token_ids), finish_reason=out.finish_reason)
                # Validate before saving an incompatible trajectory.
                make_states(trajectory, p['question'], p['prompt_ids'], directory.name)
                atomic(record_dir / (hashlib.sha256(p['uid'].encode()).hexdigest()+'.json'),
                       {'trajectory': trajectory, 'batch_wall_seconds': elapsed, 'batch_first_index': begin})
        for index, p in enumerate(batch, begin):
            path = record_dir / (hashlib.sha256(p['uid'].encode()).hexdigest()+'.json')
            t = json.loads(path.read_text())['trajectory']
            if t['uid'] != p['uid'] or t['seed'] != plan['trajectory_seeds'][index] or t['prompt_len'] != len(p['prompt_ids']):
                raise ValueError('Checkpoint identity mismatch')
            trajectories.append(t)
            states.extend(make_states(t, p['question'], p['prompt_ids'], directory.name))
        save()
        print(f'[GPU] {len(trajectories)}/{len(public)} problems | {len(states)} states', flush=True)
    if len({s['state_id'] for s in states}) != len(states) or any(set(s) != STATE_KEYS for s in states):
        raise ValueError('New state schema/uniqueness failure')
    report = dict(complete=True, problems=len(trajectories), states=len(states),
                  generated_tokens=sum(len(t['gen_ids']) for t in trajectories),
                  cut_counts={str(p): sum(s['spent_tokens']==p for s in states) for p in (512,1024,2048)},
                  engine_version=version('vllm'), selection_seed=plan['selection_seed'],
                  trajectory_seeds=plan['trajectory_seeds'],
                  reference_audit=plan['reference_audit'],
                  no_gold_in_states=True, exact_state_keys=True, history_disjoint=True)
    atomic(directory / 'audit.json', report)
    atomic(directory / 'SHA256SUMS.json', {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'})
    commit()
    return report
