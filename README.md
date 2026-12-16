# On-policy self-distillation

This PyTorch package implements response-level KL projection (KPT), the OPSD baseline and
coefficient controls. The current model generates one response per problem. Only the
teacher sees the worked solution. The student has no access to it during generation,
scoring or evaluation.

## What enters each model call

| Call | Prompt | Continuation | Gradient |
| --- | --- | --- | --- |
| Rollout | Problem and ordinary instruction | Sample one response | Off |
| Teacher | Problem, delimited reference solution and independent-solution instruction | Same student prefix | Off |
| Student | Ordinary prompt | Same student prefix | On |

Both prompts are single user messages. [Their exact wording](kpt/prompts.py) is shared
by KPT and OPSD. [Scoring](kpt/model.py) uses the original sampled token IDs. Row $t$
predicts token $t$ from the prompt and the first $t-1$ response tokens. The solver uses
all vocabulary logits before temperature or sampling filters.

For ordinary logits $z_t$ and privileged logits $u_t$, the detached target is

$$
q_t(\alpha)=\operatorname{softmax}((1-\alpha)z_t+\alpha u_t), \qquad
\frac{1}{T}\sum_t D_{\mathrm{KL}}(q_t(\alpha)\Vert p_t)\le\epsilon .
$$

[Projection](kpt/projection.py) uses the raw proposal when feasible. Otherwise it keeps
the feasible endpoint after six bisections. One coefficient covers the whole response,
including when processing it in chunks. [Training](kpt/train.py) averages over
positions within each response, then over problems, with one optimizer step per batch.

### Teacher and clipping rules

| Method | Privileged scoring policy | Where the cap applies |
| --- | --- | --- |
| OPSD | Initial policy, with student LoRA disabled | Each vocabulary contribution |
| KPT and coefficient controls | Current policy, with LoRA enabled | Sum over the vocabulary at each position |

OPSD uses $\alpha=1$ and follows the [OPSD paper](https://arxiv.org/pdf/2601.18734)
for pointwise clipping (p. 5) and the fixed teacher (p. 6). The frozen backbone and
zero-initialized LoRA update give identical predictions at initialization. Disabling
the adapter only during privileged scoring restores that policy after every update.
The current student still generates the rollout and scores its own prefix.

For $d_{t,v}=q_t(v)(\log q_t(v)-\log p_t(v))$, the OPSD loss is

$$
\frac{1}{T}\sum_{t=1}^T\sum_{v\in V}\min(d_{t,v},\tau).
$$

Only the upper tail is clipped. Negative contributions remain, so a clipped loss
can be negative. The logged `target_kl` always measures the original uncapped KL.
KPT continues to use $\min(\sum_v d_{t,v},\tau)$ at each position. Its projection
constraint also uses uncapped KL.

**Earlier runs.** The previous OPSD implementation used the current teacher and
position-level clipping. Use `--method fixed --alpha 1` to reproduce that control.
Rerun OPSD to obtain corrected results. Existing checkpoints retain their original
training objective. Paired runs share the local prompts, budgets and optimizer
settings, which can differ from the original OPSD experiments.

## Install and test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[math,sat,stats,test]'
HF_HUB_OFFLINE=1 python -m pytest -q
```

Tests build tiny Qwen3 and GPT-OSS models locally. They check both prompt views,
prefix alignment, projection, gradients, generation settings, ordered training,
adapter reload, paired configuration checks and evaluation.

## Prepare DeepMath

Provide UTF-8 JSONL with `question` or `problem`, numeric `difficulty` or `level`,
a worked solution and any available `final_answer` or `answer`. The preparer selects
the first nonblank solution in this order, `reference_solution`, `solution`, then
`r1_solution_*` in sorted order. It checks available boxed endpoints against one
another and the final answer. A final answer by itself never supplies a teacher prompt.

```bash
kpt-prepare data/deepmath.jsonl --held-out data/amc.jsonl data/aime24.jsonl data/aime25.jsonl \
  --seed 0 --output data/split
```

The preparer keeps levels 7–10, groups duplicates by Unicode and whitespace normalized
text, excludes held-out matches, and drops conflicting groups and groups without a
worked solution. It keeps the first eligible pair in input order and reserves a seeded
5% development sample. Each output row has exactly two fields.

```json
{"problem":"...","reference_solution":"..."}
```

Regenerate older problem-only splits from the source data. Short runs consume prefixes
of the same ordered stream. Use a fresh output directory for each run.

## Train and check a matched pair

Choose a positive clipping threshold in nats and a batch size in problems per update.
Both methods use the same numeric threshold with the scopes listed above.
Pin the model and tokenizer to an immutable revision. The Bash example uses
10,240 new tokens as a shared **training choice**. The training cap, batch size
and KL clipping threshold are configurable. The held-out math budget is
specified separately.

```bash
kpt-train --method matched --model Qwen/Qwen3-8B --revision "$REVISION" \
  --train data/split/train.jsonl --output runs/pair --steps 3413 \
  --batch-size "$BATCH_SIZE" --clip-kl "$KL_CAP" \
  --max-new-tokens 10240 --radius 0.004 --seed 0
kpt-check-pair runs/pair/kpt runs/pair/opsd
```

The paired command runs both methods sequentially from fresh initializations and
resets the rollout seed by position in the stream. The teacher, projection and
clipping rules vary by method.
Use `--method kpt` or `--method opsd` for separate jobs with the same arguments.
Each run writes `config.json` and `rollouts.jsonl` locally. The configuration stores
the method and the full `training_rules` mapping. The checker reports the selected
rule, labels older pairs `legacy_unversioned` and rejects mixed-version pairs.
It compares the ordered problem–solution digest, prompt and model configuration,
generation settings, adapter and optimizer options. It verifies each response's
step, index, requested cap, actual length and stopping reason. A natural EOS at the
cap is counted separately from length truncation. A context overflow raises an error
without shortening the cap.

The single-device trainer also accepts `Qwen/Qwen3-1.7B`, `openai/gpt-oss-20b` or
local model directories. MXFP4 weights are dequantized. Budget memory for the model,
both full-vocabulary logits and activations. `--chunk-size` bounds the temporary
probability buffers.

| Setting | Value |
| --- | --- |
| LoRA rank and scale | 8 and 16 |
| AdamW learning rate and maximum gradient norm | 0.00002 and 1.0 |
| Precision | BF16 |
| Training temperature, top-p, top-k | 0.6, 0.95, 20 |
| Reasoning radius | 0.004 nats per token |
| Preference comparison | 1,000 updates per radius (0.001, 0.004, 0.016, 0.040) plus OPSD |

Other defaults include `--modules q_proj k_proj v_proj o_proj`, `--weight-decay 0.01`
and training `--seed 0`. For the 64-episode Qwen3-8B run, specify 3,413 optimizer
steps. Supply cumulative optimizer step indices with `--save-steps` for intermediate
episodes 16, 32 and 48 according to the actual episode schedule. The final adapter
is always saved. For coefficient controls use `--method tokenwise`, `--method fixed
--alpha A` or `--method linear --alpha A --alpha-end B` with calibrated values.

### Training dynamics

`kpt-check-pair` reports token-weighted mean alpha and the response mean of achieved
KL before loss clipping. To inspect episode lengths, supply `--episode-ends` with a
JSON array of the actual cumulative optimizer step indices. Its last value must be
the run length. This avoids inferring individual episode boundaries from an average.

For optional diagnostics, add `--record-diagnostics` to both training runs. This
saves student completions locally. The entropy proxy is the mean negative log
probability of realized tokens under the unfiltered student. To compute verifier
reward afterwards, supply a separate JSONL with training `problem` and `answer`
fields. Answers never enter the optimization loop. The checker outputs individual
episode means and trailing eight-episode means starting at the eighth episode.

```bash
kpt-check-pair runs/pair/kpt runs/pair/opsd --episode-ends data/ends.json \
  --answers data/train_answers.jsonl
```

## Evaluation protocols

```bash
kpt-eval --model Qwen/Qwen3-8B --revision "$REVISION" --adapter runs/pair/kpt/step-3413 \
  --task math --data data/amc.jsonl --seed 100 --decoding greedy --max-new-tokens 10240
```

Omit `--adapter` for the base model. Evaluation prints JSON to standard output.

- **Main math and logic** use one greedy response per question with seed 100.
  Temperature zero is implemented with `do_sample=False`. Math uses a 10,240-token
  limit and `problem` and `answer` fields. Math-Verify checks the boxed final answer.
  Missing and malformed answers fail. For the longer math control use
  `--max-new-tokens 20480`. Each query has equal weight.
- **Sampled math audits** use `--decoding sampled --seed S` for a single stochastic
  response or `--samples 8` for Pass@8. Both use temperature 0.6, top-p 0.95 and
  top-k 20. The evaluator records the protocol with each summary. Greedy decoding
  has no sampling randomness. Changing its seed does not define a sampling audit.
- **SATQuest** uses `--task satquest` with `dimacs`, `problem_type` (`SATSP` or
  `SATDP`) and optional `format` (default `math`). The SATQuest verifier checks binary
  assignments or decisions.
- **LogicSkills and LiveCodeBench** use `--task logic` or `--task code` with
  `--verifier package.module:function`. Supply the task's `messages` or `prompt` and a
  trusted wrapper accepting `(row, completion)`. Return false for malformed responses.
  Use the external formal checker or isolated code execution harness.

### Paired accuracy and seed audits

Evaluate both adapters on the same ordered math JSONL with `--report` pointing to
a fresh local path for each. Reports retain the query and label hashes, per-query
decisions, adapter checksum, optimizer step and decoding protocol. Use a single
combined file for question-weighted aggregate comparisons.

```bash
kpt-compare --axis single --kpt runs/kpt.json --opsd runs/opsd.json
```

The single-pair command uses discordant questions for the exact two-sided McNemar
test. For repeated runs supply the files for each method in corresponding seed order.
`--axis training` varies training seeds at fixed decoding. `--axis decoding` varies
sampling seeds at fixed checkpoints. Both compute sample standard deviations and a
two-sided Welch test. For three repeats pass three paths after each method flag.
A mismatch in question order, scoring protocol or matched seeds stops the comparison.

## Fixed-prefix audits

Supply two additional teacher instruction strings as a JSON array. Each replaces
only the instruction following the reference delimiter. The problem, reference
solution and sampled student prefix stay fixed for every instruction and radius.

```bash
kpt-audit --model Qwen/Qwen3-8B --revision "$REVISION" --data data/split/dev.jsonl \
  --variants data/variants.json --seed 0
```

The sweep selects the largest radius below the pooled raw KL for each of the three
variants. Selection uses no correctness scores. Run `--posthoc` separately on rows
with an added `response` field for teacher-forced reference-token gains.
[Audit utilities](kpt/audit.py) also measure policy KL, entropy retention and cosine
distance between paired style embeddings.

### Continuation-verified token gains

For this separate probe add a verified `answer` to each problem–solution pair.
Choose the candidate pool size and number of positions explicitly.

```bash
kpt-probe --model Qwen/Qwen3-8B --revision "$REVISION" --data data/probe.jsonl \
  --candidate-k "$CANDIDATE_K" --positions "$POSITIONS" --trials 8
```

At each sampled position the probe pools the top-k candidates from both views.
It forces each token and draws eight continuations with the ordinary student under
the remaining budget. Math-Verify scores the complete response. The highest pass
count wins, with ties resolved by token ID. Each radius reuses these outcomes and
the same full-response logits. Gain ratios use positive raw gains. Unresolved
all-zero positions have null retention. The optional comparison in the output
matches a zero-pass candidate by raw log-probability gain at that prefix.
Zero observed passes describe a finite sample, not proof that a token is wrong.

## Paired preferences

```bash
kpt-eval --task preference --model Qwen/Qwen3-8B --revision "$REVISION" \
  --adapter runs/preference/kpt/step-1000 --compare-adapter runs/preference/opsd/step-1000 \
  --data data/pairs.jsonl --replicates 10000 --seed 100
```

Each row supplies `prompt` or `messages`, `preferred` and `rejected`. Score both
responses by their mean teacher-forced log probabilities without appending EOS.
One policy gives the pair count, mean margin and sample SEM. A second adapter adds
the paired difference (first minus second), a percentile bootstrap 95% interval
and a two-sided paired sign-flip test.

For a new blinded comparison supply one row per question with `id`, `prompt`,
`kpt`, `base` and `opsd`. For the full SATQuest study, use all 672 questions.
Give each of three raters only their randomized sheet. Keep the key private.
Raters enter `A`, `B` or `tie` for each item.

```bash
kpt-blind prepare --data data/comparisons.jsonl --output runs/blind --seed "$BLIND_SEED"
kpt-blind score --key runs/blind/key.json --sheets runs/blind/rater-{1,2,3}.jsonl
```

The scorer checks coverage, restores the randomized sides, then reports per-comparison
votes, majority counts, pairwise agreement and Fleiss' kappa. Three different votes
remain unresolved. These tools operate on supplied judgments.
