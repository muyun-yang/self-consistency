"""SC from original questions in the team's uid/question/gold format.

No prefix state is consumed or generated. vLLM handles a batch of problems;
the existing project's extractor, mathematical vote and grader remain shared.
"""
import csv
import hashlib
import json
from pathlib import Path
import time


def timed_generate(engine, prompts, parameters, clock=time.perf_counter):
    """Observe public engine step outputs; V1 may omit RequestOutput.metrics.

    Measure batch submission to each parent request's final output (all N
    samples), without dividing batch time by batch size or re-running inference.
    """
    original = engine.llm_engine.step
    completed = {}
    start = clock()

    def step(*args, **kwargs):
        outputs = original(*args, **kwargs)
        elapsed = clock() - start
        for output in outputs:
            if output.finished:
                completed[output.request_id] = elapsed
        return outputs

    engine.llm_engine.step = step
    try:
        outputs = engine.generate(prompts, parameters)
        wall = clock() - start
    finally:
        engine.llm_engine.step = original
    for output in outputs:
        if output.request_id not in completed:
            raise RuntimeError('Cannot observe final request timing; stop before producing incomplete latency results')
    return outputs, wall, [completed[o.request_id] for o in outputs]


def read_problems(directory):
    try:
        from scripts.dev300_collection import read_rows
    except ModuleNotFoundError:
        from dev300_collection import read_rows
    directory = Path(directory)
    problems = read_rows(directory / 'problems.jsonl')
    public = read_rows(directory / 'problems_nogold.jsonl')
    keys = {'uid', 'question', 'gold', 'source', 'index', 'source_id', 'level', 'subject'}
    if not problems or any(set(p) != keys or p['source'] != 'math_train' for p in problems):
        raise ValueError('Expected team-format MATH train problems')
    if len({p['uid'] for p in problems}) != len(problems):
        raise ValueError('Duplicate problem UIDs')
    if public != [{'uid': p['uid'], 'question': p['question']} for p in problems]:
        raise ValueError('Public and private problem lists differ')
    selection = json.loads((directory / 'selection.json').read_text())
    audit = json.loads((directory / 'reference_audit.json').read_text())
    if audit.get('gold_matches') != 300 or audit.get('prompt_matches') != 657 or audit.get('state_id_matches') != 657:
        raise ValueError('Complete reference audit is required before SC generation')
    if selection['selected_uids'] != [p['uid'] for p in problems]:
        raise ValueError('Problem IDs differ from audited selection')
    return problems


def score_samples(tokenizer, samples, gold, question, eos_ids):
    from src.evaluation.math500 import extract_math_answer, math_majority_vote, math_answers_equivalent
    answers, raw, counts, missing_eos = [], [], [], []
    for sample in samples:
        ids = list(sample['gen_ids'])
        text = tokenizer.decode(ids, skip_special_tokens=False)
        raw.append(text)
        answers.append(extract_math_answer(text) if 151668 in ids else None)
        # No custom stops are configured. A 'stop' is EOS; some engines hide it.
        hidden_eos = sample['finish_reason'] == 'stop' and (not ids or ids[-1] not in eos_ids)
        missing_eos.append(int(hidden_eos))
        counts.append(len(ids) + int(hidden_eos))
    voted = math_majority_vote(answers, question=question)
    return dict(raw_responses=raw, sample_answers=answers, voted_answer=voted,
                correct=int(math_answers_equivalent(gold, voted, question=question)),
                generated_tokens=counts, inferred_unreturned_eos=missing_eos,
                total_generated_tokens=sum(counts),
                truncated=[s['finish_reason'] == 'length' for s in samples])


def collect(directory, config, commit=lambda: None):
    from importlib.metadata import version
    import subprocess
    import sys
    import time
    from vllm import LLM, SamplingParams
    from dev300_collection import MODEL, REVISION, render, atomic, write_rows, sha, PROMPT_SHA
    from src.evaluation.math500 import EVALUATION_VERSION
    directory = Path(directory)
    dataset_dir = Path('/workspace/team_dataset')
    problems = read_problems(dataset_dir)
    public = [{'uid': p['uid'], 'question': p['question']} for p in problems]
    template = Path('/workspace/prompt.txt').read_text()
    if hashlib.sha256(template.encode()).hexdigest() != PROMPT_SHA:
        raise ValueError('Prompt differs from team spec')
    directory.mkdir(parents=True, exist_ok=True)
    records = directory / 'records'
    records.mkdir(exist_ok=True)
    manifest = {**config, 'evaluation_version': EVALUATION_VERSION,
        'packages': {p: version(p) for p in ('vllm', 'torch', 'transformers', 'math-verify')},
        'problem_ids': [p['uid'] for p in problems], 'dataset_split': 'train',
        'dataset_role': 'MATH source train split; held-out status requires all methods training/tuning provenance',
        'seed_rule': '(seed + problem position) % 2**32; one vLLM request with n samples',
        'latency_definition': 'batch submission to observed final engine-step output per problem (all N samples); includes batch enqueue',
        'batch_time_definition': 'wall time for each engine.generate call, excluding grading and model load',
        'cost_policy': 'all returned generated IDs plus one EOS if engine stopped at EOS but omitted that ID'}
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Configuration, code or environment changed; refusing resume')
    atomic(manifest_path, manifest)
    atomic(directory / 'runtime.json', {'python': sys.version,
        'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True),
        'pip_freeze': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)})
    for name in ('problems.jsonl', 'problems_nogold.jsonl', 'selection.json', 'reference_audit.json'):
        (directory / name).write_bytes((dataset_dir / name).read_bytes())
    engine = None
    all_rows = []
    for begin in range(0, len(public), config['batch_size']):
        batch = public[begin:begin+config['batch_size']]
        pending = [(i, p) for i, p in enumerate(batch, begin)
                   if not (records / f'{i:05d}.json').exists()]
        if pending:
            if engine is None:
                engine = LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
                    dtype='bfloat16', quantization=None, tensor_parallel_size=1,
                    max_model_len=16384, max_num_seqs=config['batch_size']*config['num_samples'],
                    gpu_memory_utilization=0.90, enable_prefix_caching=True,
                    seed=config['seed'], enforce_eager=True)
            tokenizer = engine.get_tokenizer()
            prompts = [render(tokenizer, template, p['question']) for _, p in pending]
            if any(len(ids) + config['total_budget']//config['num_samples'] > 16384 for ids in prompts):
                raise ValueError('Prompt plus requested generation exceeds model context')
            parameters = [SamplingParams(n=config['num_samples'], temperature=0.6, top_p=0.95,
                top_k=20, max_tokens=config['total_budget']//config['num_samples'],
                seed=(config['seed']+i) % 2**32) for i, _ in pending]
            outputs, batch_wall, latencies = timed_generate(
                engine, [{'prompt_token_ids': ids} for ids in prompts], parameters)
            timing_path = directory / 'batch_timings.json'
            timings = json.loads(timing_path.read_text()) if timing_path.exists() else []
            timings.append({'batch_first_position': begin, 'problem_positions': [i for i, _ in pending],
                            'engine_wall_seconds': batch_wall})
            atomic(timing_path, timings)
            if len(outputs) != len(pending):
                raise ValueError('Engine output count mismatch')
            eos = {tokenizer.eos_token_id}
            model_eos = engine.llm_engine.get_model_config().hf_config.eos_token_id
            eos.update(model_eos if isinstance(model_eos, list) else [model_eos])
            for ((i, p), ids, output, latency) in zip(pending, prompts, outputs, latencies):
                if list(output.prompt_token_ids) != ids or len(output.outputs) != config['num_samples']:
                    raise ValueError('Prompt or sample count changed')
                samples = [dict(j=s.index, gen_ids=list(s.token_ids), finish_reason=s.finish_reason,
                                stop_reason=s.stop_reason) for s in sorted(output.outputs, key=lambda s: s.index)]
                # Gold enters only here, after generation has completed.
                scored = score_samples(tokenizer, samples, problems[i]['gold'], p['question'], eos)
                if any(n > config['total_budget']//config['num_samples'] for n in scored['generated_tokens']):
                    raise ValueError('Generated token accounting exceeds the per-sample cap; inspect engine EOS semantics')
                row = dict(uid=p['uid'], question=p['question'], gold=problems[i]['gold'],
                    problem_position=i, seed=(config['seed']+i) % 2**32,
                    prompt_ids=ids, samples=samples, **scored,
                    request_latency_seconds=latency, batch_wall_seconds=batch_wall, batch_first_position=begin)
                atomic(records / f'{i:05d}.json', row)
            commit()
        for i, p in enumerate(batch, begin):
            row = json.loads((records / f'{i:05d}.json').read_text())
            if row['uid'] != p['uid']:
                raise ValueError('Checkpoint question mismatch')
            all_rows.append(row)
        write_rows(directory / 'results.jsonl', all_rows)
        atomic(directory / 'progress.json', {'completed': len(all_rows), 'requested': len(public)})
        commit()
        print(f'[SC] {len(all_rows)}/{len(public)} | correct={sum(r["correct"] for r in all_rows)}', flush=True)
    summary = dict(complete=True, problems=len(all_rows), correct=sum(r['correct'] for r in all_rows),
        accuracy=sum(r['correct'] for r in all_rows)/len(all_rows),
        average_generated_tokens=sum(r['total_generated_tokens'] for r in all_rows)/len(all_rows),
        truncation_rate=sum(sum(r['truncated']) for r in all_rows)/(len(all_rows)*config['num_samples']),
        average_request_latency_seconds=(sum(r['request_latency_seconds'] for r in all_rows)/len(all_rows)
            if all(r['request_latency_seconds'] is not None for r in all_rows) else None),
        total_recorded_engine_batch_seconds=sum(t['engine_wall_seconds']
            for t in json.loads((directory / 'batch_timings.json').read_text())),
        total_budget=config['total_budget'], num_samples=config['num_samples'],
        dataset_split='train', evaluation_version=EVALUATION_VERSION)
    atomic(directory / 'summary.json', summary)
    fields = ['uid','correct','voted_answer','total_generated_tokens','request_latency_seconds','seed']
    with (directory / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
    atomic(directory / 'SHA256SUMS.json', {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json' and not p.name.endswith('.lock')})
    commit()
    return summary
