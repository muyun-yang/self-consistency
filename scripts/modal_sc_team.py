"""SC baseline from original team-format MATH train problems, using vLLM.

Uses the already CPU-audited selection; does not generate states or new questions.
"""
import hashlib
import json
import os
from pathlib import Path
import re

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MODAL_SC_GPU', 'L40S')
if GPU not in ('L40S', 'A100-40GB', 'A100-80GB', 'H100!'):
    raise ValueError('Choose a fixed GPU type')
DEFAULT_DATA = 'counterfactual_pilot_bundle/shared_baseline_train200_v1'
PROMPT = ROOT / DEFAULT_DATA / 'prompt.txt'
MODEL = 'Qwen/Qwen3-14B'
REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'
app = modal.App('cactest-sc-team-baseline')
cache = modal.Volume.from_name('cactest-baseline-model-cache', create_if_missing=True)
results = modal.Volume.from_name('cactest-sc-team-baseline-results', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('vllm==0.11.0', 'transformers==4.55.2', 'datasets==4.3.0',
                 'huggingface-hub==0.36.0', 'math-verify[antlr4_13_2]==0.9.0')
    .env({'HF_HOME': '/cache/huggingface', 'PYTHONPATH': '/workspace', 'PYTHONUNBUFFERED': '1'})
    .add_local_dir(ROOT / 'src', '/workspace/src', copy=True,
                   ignore=['**/__pycache__/**', '**/*.pyc'])
    .add_local_file(ROOT / 'scripts/dev300_collection.py', '/workspace/dev300_collection.py', copy=True)
    .add_local_file(ROOT / 'scripts/sc_vllm_baseline.py', '/workspace/sc_vllm_baseline.py', copy=True)
    .add_local_file(PROMPT, '/workspace/prompt.txt', copy=True))


@app.function(image=image, volumes={'/cache': cache}, cpu=1, memory=4096, timeout=3600, retries=0)
def warm_cache():
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(MODEL, revision=REVISION)
    finally:
        cache.commit()


@app.function(image=image, gpu=GPU, volumes={'/cache': cache, '/results': results},
              cpu=4, memory=32768, timeout=14400, max_containers=1, scaledown_window=2, retries=0)
def generate(config, run_id, payload):
    import fcntl
    from sc_vllm_baseline import collect
    results.reload()
    dataset_dir = Path('/workspace/team_dataset')
    dataset_dir.mkdir(exist_ok=True)
    for name, content in payload.items():
        if name not in config['dataset_sha256'] or hashlib.sha256(content).hexdigest() != config['dataset_sha256'][name]:
            raise ValueError('Dataset payload checksum mismatch')
        (dataset_dir / name).write_bytes(content)
    directory = Path('/results') / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect(directory, config, results.commit)


@app.function(image=image, volumes={'/results': results}, timeout=120, retries=0)
def list_files(run_id):
    results.reload()
    return [p.name for p in (Path('/results') / run_id).iterdir() if p.is_file() and not p.name.endswith('.lock')]


def download(run_id, output_dir):
    if not re.fullmatch(r'sc_team_[0-9a-f]{16}', run_id):
        raise ValueError('Invalid run ID')
    directory = Path(output_dir) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    for name in list_files.remote(run_id):
        temporary = directory / ('.'+name+'.download')
        with temporary.open('wb') as handle:
            for chunk in results.read_file('/'+run_id+'/'+name):
                handle.write(chunk)
        temporary.replace(directory / name)
    print(f'Downloaded SC baseline: {directory}; completion requires summary.json complete=true', flush=True)


@app.local_entrypoint()
def main(dataset_dir: str = DEFAULT_DATA, total_budget: int = 4096, num_samples: int = 2,
         batch_size: int = 2, seed: int = 42, plan_only: bool = False,
         download_run: str = '', output_dir: str = 'results/modal_sc_team'):
    if download_run:
        download(download_run, output_dir)
        return
    if total_budget not in (1024,2048,4096,8192) or num_samples not in (1,2,4):
        raise ValueError('Use B=1024/2048/4096/8192 and N=1/2/4')
    if not 1 <= batch_size <= 8 or seed < 0:
        raise ValueError('Invalid batch size or seed')
    dataset = Path(dataset_dir)
    names = ('problems.jsonl','problems_nogold.jsonl','selection.json','reference_audit.json')
    payload = {name: (dataset / name).read_bytes() for name in names}
    problems = [json.loads(line) for line in payload['problems.jsonl'].splitlines() if line.strip()]
    public = [json.loads(line) for line in payload['problems_nogold.jsonl'].splitlines() if line.strip()]
    audit = json.loads(payload['reference_audit.json'])
    selection = json.loads(payload['selection.json'])
    if (not problems or len({p['uid'] for p in problems}) != len(problems)
            or public != [{'uid':p['uid'],'question':p['question']} for p in problems]
            or selection['selected_uids'] != [p['uid'] for p in problems]
            or audit.get('gold_matches') != 300 or audit.get('prompt_matches') != 657
            or audit.get('state_id_matches') != 657):
        raise ValueError('Dataset/reference audit did not pass')
    sources = [*sorted((ROOT/'src').rglob('*.py')), ROOT/'scripts/modal_sc_team.py',
               ROOT/'scripts/sc_vllm_baseline.py',ROOT/'scripts/dev300_collection.py',PROMPT]
    config = dict(model=MODEL, revision=REVISION, dtype='bfloat16', gpu=GPU,
        total_budget=total_budget, num_samples=num_samples, batch_size=batch_size, seed=seed,
        dataset_sha256={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()},
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    run_id = 'sc_team_'+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    print(f'Run ID: {run_id} | {len(problems)} original train questions | '
          f'SC N={num_samples} x {total_budget//num_samples} | {GPU}', flush=True)
    print('No state generation. Pass this exact problems_nogold.jsonl to BF/Adaptive.', flush=True)
    if plan_only:
        print('Plan only; no remote calls.',flush=True)
        return
    warm_cache.remote()
    call = generate.spawn(config, run_id, payload)
    print(f'CLOUD SUBMITTED | {call.object_id}; disconnect only with --detach',flush=True)
    print(f'Download later: python -m modal run scripts/modal_sc_team.py --download-run {run_id}',flush=True)
    print(json.dumps(call.get(),indent=2),flush=True)
    download(run_id,output_dir)
