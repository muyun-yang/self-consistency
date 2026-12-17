"""CPU replay of SC extraction, equivalence voting, grading and token counts.

This checks reproducibility of the saved automatic metric. It is not a manual
semantic audit of answers or a corrected-gold evaluation. No model is loaded.
"""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
DEFAULT_ROOT=HERE if (HERE/'runs').exists() else HERE.parent/'results/handoffs/sc_train200_full_evidence_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--local-files-only',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    sys.path.insert(0,str(root))
    from transformers import AutoTokenizer
    from scripts.sc_vllm_baseline import score_samples
    from src.evaluation.math500 import EVALUATION_VERSION

    required={'math-verify':'0.9.0','sympy':'1.14.0','latex2sympy2_extended':'1.11.0','antlr4-python3-runtime':'4.13.2'}
    for package,expected in required.items():
        if version(package)!=expected:
            raise ValueError(f'{package} must be {expected} to match the original grading stack')
    manifest_files=sorted((root/'runs').glob('*/manifest.json'))
    if len(manifest_files)!=3:
        raise ValueError('Expected all three original runs')
    manifests=[json.loads(p.read_text()) for p in manifest_files]
    common=manifests[0]
    tok=AutoTokenizer.from_pretrained(common['model'],revision=common['revision'],local_files_only=args.local_files_only)
    eos_ids={tok.eos_token_id,tok.convert_tokens_to_ids('<|endoftext|>'),tok.convert_tokens_to_ids('<|im_end|>')}
    problem_order=[p['uid'] for p in read_rows(root/'shared_input/problems_nogold.jsonl')]
    gold_by_id={p['uid']:p for p in read_rows(root/'shared_input/problems.jsonl')}
    reports=[];checks=[];mismatches=[]
    replay_fields=('raw_responses','sample_answers','voted_answer','correct','generated_tokens',
                   'inferred_unreturned_eos','total_generated_tokens','truncated')
    for manifest_file,m in zip(manifest_files,manifests):
        run=manifest_file.parent
        if m['model']!=common['model'] or m['revision']!=common['revision'] or m['evaluation_version']!=EVALUATION_VERSION:
            raise ValueError('Different model or evaluator')
        for name,digest in json.loads((run/'SHA256SUMS.json').read_text()).items():
            if sha(run/name)!=digest:raise ValueError(f'Original artifact checksum mismatch: {run.name}/{name}')
        for relative,digest in m['code_sha256'].items():
            if relative.startswith('src/evaluation/') or relative=='scripts/sc_vllm_baseline.py':
                if sha(root/relative)!=digest:raise ValueError(f'Original grading source mismatch: {relative}')
        rows=read_rows(run/'results.jsonl')
        if len(rows)!=200 or [r['uid'] for r in rows]!=problem_order:
            raise ValueError('Question count/order differs from shared fixed 200')
        count=0;bad=0
        for index,r in enumerate(rows):
            reference=gold_by_id[r['uid']]
            if r['question']!=reference['question'] or r['gold']!=reference['gold']:
                raise ValueError('Stored gold/question differs from frozen input')
            if len(r['samples'])!=2 or len(r['raw_responses'])!=2:
                raise ValueError('Missing raw samples')
            replay=score_samples(tok,r['samples'],r['gold'],r['question'],eos_ids)
            diff=[f for f in replay_fields if replay[f]!=r[f]]
            count+=replay['correct'];bad+=bool(diff)
            checks.append(dict(budget=m['total_budget'],uid=r['uid'],stored_correct=r['correct'],
                replayed_correct=replay['correct'],matches=not diff,mismatch_fields=';'.join(diff)))
            if diff:mismatches.append(dict(budget=m['total_budget'],uid=r['uid'],
                differences={f:{'saved':r[f],'replayed':replay[f]} for f in diff}))
            if (index+1)%50==0:print(f'B={m["total_budget"]}: replayed {index+1}/200',flush=True)
        summary=json.loads((run/'summary.json').read_text())
        if not summary['complete'] or summary['correct']!=sum(r['correct'] for r in rows):
            raise ValueError('Original completion/summary mismatch')
        reports.append(dict(budget=m['total_budget'],run_id=run.name,problems=200,samples=400,
            raw_texts_and_token_ids_present=400,missing_raw_log_problems=0,
            saved_correct=summary['correct'],replayed_correct=count,replayed_accuracy=count/200,
            rows_with_replay_mismatch=bad))
    report=dict(automatic_replay_passed=not mismatches,
        meaning='Saved metric reproduced from raw IDs/texts using the original extraction/voting/grading code; not a semantic audit',
        evaluation_version=EVALUATION_VERSION,model=common['model'],revision=common['revision'],
        replay_packages={p:version(p) for p in (*required,'transformers','tokenizers')},
        semantic_or_manual_audit='not performed; no reassignment of the team\'s manual audit unknown counts',
        original_gold_preserved=True,gpu_or_model_generation=False,runs=reports,mismatches=mismatches)
    (root/'automatic_replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (root/'replay_problem_checks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]));writer.writeheader();writer.writerows(checks)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if mismatches:raise SystemExit(1)


if __name__=='__main__':main()
