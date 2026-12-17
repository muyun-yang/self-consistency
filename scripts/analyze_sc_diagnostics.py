"""CPU-only, post-hoc SC diagnostics from immutable saved generation records.

The EOS-cleaned score is a separate sensitivity analysis, never a replacement
for the recorded shared-v5 metric. No tokenizer/model weights or GPU are loaded.
"""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN_IDS = ('sc_team_4aa76d7f778e8865', 'sc_team_f7558219b803ada8',
           'sc_team_2006b502c1cb6d38')
TERMINAL_SPECIAL = re.compile(r'(?:<\|im_end\|>|<\|endoftext\|>)\s*$')


def clean_terminal_special(answer):
    """Remove only trailing Qwen EOS spellings from an isolated answer string."""
    if answer is None:
        return None
    cleaned = answer.strip()
    while TERMINAL_SPECIAL.search(cleaned):
        cleaned = TERMINAL_SPECIAL.sub('', cleaned).rstrip()
    return cleaned or None


def unique_plurality(answers):
    counts = Counter(a for a in answers if a is not None)
    ranked = counts.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def wilson(correct, total):
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z*z / total
    centre = (proportion + z*z / (2*total)) / denominator
    half = z * math.sqrt(proportion*(1-proportion)/total + z*z/(4*total*total)) / denominator
    return [centre-half, centre+half]


def paired_interval(before, after, repeats, seed):
    differences = [b-a for a, b in zip(before, after)]
    if not differences or len(before) != len(after) or repeats < 100:
        raise ValueError('Need aligned observations and at least 100 bootstrap repetitions')
    rng = random.Random(seed)
    values = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                    for _ in range(repeats))
    return [values[int(.025*(repeats-1))], values[int(.975*(repeats-1))]]


def diagnose_row(row):
    from src.evaluation.math500 import (_clean_answer, _parse_answer,
                                       math_answers_equivalent, math_majority_vote)
    answers = row['sample_answers']
    if len(answers) != 2 or len(row['samples']) != 2:
        raise ValueError('This diagnostic is defined for N=2 records')
    question, gold = row['question'], row['gold']

    def valid(answer):
        return bool(answer is not None and _clean_answer(answer)
                    and _parse_answer(_clean_answer(answer), question=question))

    parsed = [valid(a) for a in answers]
    vote = math_majority_vote(answers, question=question)
    score = int(math_answers_equivalent(gold, vote, question=question))
    if vote != row['voted_answer'] or score != row['correct']:
        raise ValueError(f'Original vote or score did not replay for {row["uid"]}')
    sample_correct = [int(math_answers_equivalent(gold, a, question=question))
                      if is_valid else 0 for a, is_valid in zip(answers, parsed)]
    cleaned = [clean_terminal_special(a) for a in answers]
    cleaned_parsed = [valid(a) for a in cleaned]
    cleaned_vote = math_majority_vote(cleaned, question=question)
    cleaned_score = int(math_answers_equivalent(gold, cleaned_vote, question=question))
    exact_vote = unique_plurality([a.strip() if is_valid else None
                                   for a, is_valid in zip(answers, parsed)])
    valid_count = sum(parsed)
    if vote is None:
        category = 'no_parseable_candidate' if valid_count == 0 else 'tie'
    else:
        category = 'selected_correct' if score else 'selected_incorrect'
    if cleaned_vote is None:
        cleaned_category = 'no_parseable_candidate' if not any(cleaned_parsed) else 'tie'
    else:
        cleaned_category = 'selected_correct' if cleaned_score else 'selected_incorrect'
    return dict(uid=row['uid'], gold=gold, original_answers=answers,
        original_vote=vote, original_correct=score, original_category=category,
        thinking_ended=sum(151668 in s['gen_ids'] for s in row['samples']),
        length_limited=sum(s['finish_reason'] == 'length' for s in row['samples']),
        extracted=sum(a is not None for a in answers), parsed=sum(parsed),
        valid_count=valid_count,
        first_stored_sample_correct=sample_correct[0],
        oracle_any_stored_sample_correct=max(sample_correct),
        exact_vote=exact_vote,
        exact_vote_correct=int(math_answers_equivalent(gold, exact_vote, question=question)),
        cleaned_answers=cleaned, terminal_cleaned_samples=sum(a != b for a,b in zip(answers,cleaned)),
        cleaned_parsed=sum(cleaned_parsed), cleaned_vote=cleaned_vote,
        cleaned_correct=cleaned_score, cleaned_category=cleaned_category,
        cleaned_answer_available=int(cleaned_vote is not None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dirs', nargs='+', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/sc_diagnostics_20261216')
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap_repeats < 100:
        parser.error('Use at least 100 bootstrap repetitions')
    required = {'math-verify':'0.9.0', 'sympy':'1.14.0',
                'latex2sympy2_extended':'1.11.0', 'antlr4-python3-runtime':'4.13.2'}
    for package, expected in required.items():
        if version(package) != expected:
            raise ValueError(f'{package} must be {expected}; use the separate audit environment')
    sources = args.run_dirs or [ROOT/'results/team_train200_sc/evidence/runs'/name for name in RUN_IDS]
    output = args.output_dir.resolve()
    if any(output == p.resolve() or output in p.resolve().parents for p in sources):
        raise ValueError('Diagnostic output must not overwrite a source directory')
    output.mkdir(parents=True, exist_ok=True)
    all_details, summaries, common_ids = [], [], None
    for source in sources:
        manifest = json.loads((source/'manifest.json').read_text())
        saved_summary = json.loads((source/'summary.json').read_text())
        if not saved_summary.get('complete') or manifest['num_samples'] != 2:
            raise ValueError('Require a complete N=2 run')
        for name, digest in json.loads((source/'SHA256SUMS.json').read_text()).items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Original artifact changed: {source.name}/{name}')
        for relative, digest in manifest['code_sha256'].items():
            if relative.startswith('src/evaluation/'):
                if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Original evaluator source changed: {relative}')
        rows = [json.loads(s) for s in (source/'results.jsonl').read_text().splitlines() if s.strip()]
        ids = [r['uid'] for r in rows]
        if len(ids) != 200 or len(set(ids)) != 200 or (common_ids is not None and ids != common_ids):
            raise ValueError('Require aligned, unique, complete 200-question runs')
        common_ids = ids
        details = [diagnose_row(r) for r in rows]
        before = [r['original_correct'] for r in details]
        after = [r['cleaned_correct'] for r in details]
        if sum(before) != saved_summary['correct']:
            raise ValueError('Original summary mismatch')
        counts = Counter(r['original_category'] for r in details)
        cleaned_counts = Counter(r['cleaned_category'] for r in details)
        item = dict(budget=manifest['total_budget'], run_id=source.name, problems=len(rows), samples=2*len(rows),
            original_correct=sum(before), original_accuracy=sum(before)/len(rows),
            original_wilson_95=wilson(sum(before), len(rows)),
            thinking_ended=sum(r['thinking_ended'] for r in details),
            length_limited=sum(r['length_limited'] for r in details),
            extracted=sum(r['extracted'] for r in details), parsed=sum(r['parsed'] for r in details),
            original_problem_categories={k:counts[k] for k in ('no_parseable_candidate','tie','selected_incorrect','selected_correct')},
            cleaned_problem_categories={k:cleaned_counts[k] for k in ('no_parseable_candidate','tie','selected_incorrect','selected_correct')},
            first_stored_sample_correct=sum(r['first_stored_sample_correct'] for r in details),
            oracle_any_stored_sample_correct=sum(r['oracle_any_stored_sample_correct'] for r in details),
            exact_vote_correct=sum(r['exact_vote_correct'] for r in details),
            terminal_cleaned_samples=sum(r['terminal_cleaned_samples'] for r in details),
            cleaned_parsed=sum(r['cleaned_parsed'] for r in details),
            eos_cleaned_correct=sum(after), eos_cleaned_accuracy=sum(after)/len(rows),
            eos_cleaned_answer_available=sum(r['cleaned_answer_available'] for r in details),
            cleaned_gains=sum(b>a for a,b in zip(before,after)),
            cleaned_losses=sum(b<a for a,b in zip(before,after)),
            cleaned_minus_original_bootstrap95=paired_interval(before,after,args.bootstrap_repeats,42),
            input_results_sha256=hashlib.sha256((source/'results.jsonl').read_bytes()).hexdigest())
        for r in details:
            r['budget'] = manifest['total_budget']
        all_details.extend(details)
        summaries.append(item)
        print(f'B={item["budget"]}: original={sum(before)}/200; EOS-cleaned diagnostic={sum(after)}/200', flush=True)
    summaries.sort(key=lambda r:r['budget'])
    report = dict(complete=True, gpu_generation=False, analysis='Post-hoc diagnostics, not predeclared confirmatory trials',
        original_metric_unchanged=True, packages={p:version(p) for p in required},
        eos_rule=TERMINAL_SPECIAL.pattern, bootstrap_repeats=args.bootstrap_repeats,
        bootstrap_seed=42, intervals_note='Within the fixed problem set; not uncertainty over seeds or grading correctness',
        first_sample_note='First sample of the existing N=2 run at B/2; NOT a new N=1 full-budget baseline',
        oracle_note='Uses gold to choose a successful parseable sample; diagnostic upper bound, not a deployable method',
        exact_vote_note='Same originally parseable candidate set; strings only replace equivalence grouping',
        cleaned_note='Only trailing Qwen EOS spellings removed; unchanged gold and Math-Verify. No global evaluator repair or BF/controller rescoring.',
        runs=summaries)
    (output/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'problem_diagnostics.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in all_details))
    with (output/'answer_review.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['budget','uid','gold','original_answers','original_vote',
            'original_correct','original_category','cleaned_answers','cleaned_vote','cleaned_correct'])
        writer.writeheader()
        for r in all_details:
            writer.writerow({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],list) else r[k] for k in writer.fieldnames})
    lines = ['# SC post-hoc diagnostics', '', 'CPU only. Original scores and generation artifacts are unchanged.', '',
        '| B | Thinking ended / 400 | Extracted / 400 | Parseable / 400 | No valid candidate / 200 | Tie / 200 | Original correct | EOS-cleaned diagnostic correct |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f'| {r["budget"]} | {r["thinking_ended"]} | {r["extracted"]} | {r["parsed"]} | {r["original_problem_categories"]["no_parseable_candidate"]} | {r["original_problem_categories"]["tie"]} | {r["original_correct"]} | {r["eos_cleaned_correct"]} |')
    lines += ['', 'EOS-cleaned results are post-hoc sensitivity scores, not the official shared-v5 score.',
        'All methods need the same raw-output repair and rescoring before comparing corrected scores.',
        'The oracle uses gold; the first stored sample is not a full-budget Single experiment.',
        'Intervals reflect problem resampling only, not multiple model seeds or human grading validation.',
        'Use answer_review.csv for manual review; it contains no new human correctness judgments.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    tex = [r'\begin{table}[t]',r'\caption{Post-hoc SC answer funnel. Thinking-end, extraction and parsing counts use 400 samples; no-valid and tie counts use 200 problems. Original generation and shared-v5 scores are unchanged.}',
        r'\label{tab:sc-funnel}\centering\footnotesize',r'\begin{tabular}{rrrrrr}',r'\toprule',
        r'Cap & Think end & Extracted & Parsed & No valid & Ties\\',r'\midrule']
    for r in summaries:
        tex.append(f'{r["budget"]} & {r["thinking_ended"]} & {r["extracted"]} & {r["parsed"]} & {r["original_problem_categories"]["no_parseable_candidate"]} & {r["original_problem_categories"]["tie"]}'+r'\\')
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (output/'sc_funnel.tex').write_text('\n'.join(tex)+'\n')
    print(f'Diagnostics saved to {output}',flush=True)


if __name__ == '__main__':
    main()
