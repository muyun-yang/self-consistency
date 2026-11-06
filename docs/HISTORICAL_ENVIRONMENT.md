# Historical local environment

The two archived 100-problem runs recorded these versions:

| Package | Version |
|---|---|
| torch | 2.6.0+cu124 |
| transformers | 5.20.2 |
| datasets | 5.1.0 |
| math-verify | 0.9.0 |

This is provenance from the saved run manifests, not a complete dependency lock.
In particular, accelerate and tokenizer package versions were not recorded there.
The model revision is null, so exact historical weight/tokenizer reproduction
cannot be guaranteed. Future shared runs should freeze revisions and record
`python -m pip freeze`, GPU/driver details and the code commit.

Original manifests use evaluator v2. Published 57/100 and 40/100 results use v4
offline rescoring of the same generations. Preserved JSON provenance paths can
refer to the original machine or pre-organization directories; use the files in
`results/baselines/single_sc/benchmark/` rather than editing sealed artifacts.
