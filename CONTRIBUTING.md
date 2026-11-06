# Team collaboration

This repository contains Single / Self-Consistency and the infrastructure it
depends on. CACTest imports a fixed snapshot of this repository as a Git submodule.
Other method owners maintain their own repositories and can synchronize their code into CACTest.
The ownership notes below apply inside this SC subproject; they do not require
other members to use this subproject's source layout.

- SC owner: `src/methods/self_consistency.py`, SC-specific experiments and reports.
- BF owner: maintain the BF project in a sibling directory.
- Controller/action owners: maintain their projects in sibling directories.
- Shared files: `src/backends/`, `src/evaluation/`, budget/state helpers and datasets.
  Discuss protocol changes in a pull request with affected method owners.

Use a branch for each change, for example `sc/answer-coverage` or `bf/initial`.
Open a pull request to main and describe behavior, protocol impact and validation.
Do not commit virtual environments, access tokens, model weights or SSH keys.
Keep archived results immutable; save rescoring as new artifacts.

Before comparing methods, follow
[the alignment handoff](results/reports/SC_BF_ALIGNMENT_HANDOFF.md).
Match problem IDs/text/gold, model precision/revision, prompt, scoring and budget
accounting. Method-specific instructions and control tokens should be documented.

Run the relevant tests locally before merging. For this initial SC subset:

```bash
python -m unittest discover -s tests -v
```

These tests use saved or simulated generation rather than downloading a model.
Actual model smoke runs and GPU benchmarks are separate checks.

After pushing an SC change, fetch this repository in the CACTest submodule, check out the desired pushed
commit, then commit and push the `self_consistency` pointer in CACTest. A push
here alone does not update CACTest. Readers need access to this repository. Never commit environment directories or SSH credentials.
