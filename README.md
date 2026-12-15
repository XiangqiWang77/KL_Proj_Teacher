# KL-Projected Teacher

PyTorch implementation of **A KL-Projected Teacher Can Be Better for On-Policy Self-Distillation**.

## Training objective

For each problem, the current model samples one response from the ordinary chat prompt.
The same weights score every realized prefix twice. Only the second view receives the
answer-free system instruction in [prompts.py](kpt/prompts.py). Given the ordinary and
privileged logits $z_t$ and $u_t$, the detached target is

$$
q_t(\alpha)=\operatorname{softmax}((1-\alpha)z_t+\alpha u_t), \qquad
\frac{1}{T}\sum_t D_{\mathrm{KL}}(q_t(\alpha)\Vert p_t)\le\epsilon .
$$

[Projection](kpt/projection.py) accepts the raw proposal when feasible. Otherwise it
keeps the feasible endpoint after six bisections. All positions in a response share
one coefficient. Softmax covers the entire vocabulary. Temperature and top-k/top-p
apply only to sampling.

[Training](kpt/train.py) clips each token's forward KL, averages within each response,
then averages over problems. The optimizer updates once per batch. The next batch uses
fresh rollouts. The same code path trains OPSD with $\alpha=1$.

## Install and test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[math,sat,test]'
HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests construct tiny Qwen3 and GPT-OSS models locally. They cover projection,
detachment, gradient scaling, causal alignment, LoRA updates, adapter reload,
data isolation and evaluation. The training loop uses a single device.

## Prepare DeepMath

Provide UTF-8 JSONL with `question` or `problem`, numeric `difficulty` or `level`,
and any available `final_answer`, `answer`, `solution` or `r1_solution_*` fields.
Each held-out math file must supply problem text.

```bash
kpt-prepare data/deepmath.jsonl --held-out data/amc.jsonl data/aime24.jsonl data/aime25.jsonl \
  --seed 0 --output data/split
```

The preparer keeps levels 7–10, normalizes Unicode and whitespace for matching,
excludes held-out matches and drops groups with conflicting answers or boxed solution
endpoints. It retains the first original problem text in input order and reserves a
seeded 5% development sample. Both output streams contain only `{"problem": "..."}`.
Shorter runs consume prefixes of the same stream. Use a fresh output directory.

## Run a matched pair

The paper specifies per-token clipping but omits the cap and batch size. Set
`TOKEN_KL_CAP` (positive, in nats) and `BATCH_SIZE` (problems per optimizer step)
to the same values for both runs. Set `REVISION` to a model commit to pin both
weights and tokenizer. The example uses Bash.

```bash
common=(--model Qwen/Qwen3-8B --revision "$REVISION" --train data/split/train.jsonl
        --steps 3413 --batch-size "$BATCH_SIZE" --clip-kl "$TOKEN_KL_CAP" --seed 0)
kpt-train "${common[@]}" --method kpt --radius 0.004 --output runs/kpt
kpt-train "${common[@]}" --method opsd --output runs/opsd
```

For a local model directory, omit `--revision`. Other backbones are `Qwen/Qwen3-1.7B`
and `openai/gpt-oss-20b`. MXFP4 weights are dequantized for training. Size memory for
the model, both full-vocabulary logits and activations. `--chunk-size` controls the
temporary probability buffers.

| Setting | Value |
| --- | --- |
| LoRA rank and scale | 8 and 16 |
| AdamW learning rate and maximum gradient norm | 0.00002 and 1.0 |
| Precision | BF16 |
| Sampling temperature, top-p, top-k | 0.6, 0.95, 20 |
| Reasoning radius | 0.004 nats per token |
| Preference runs | 1,000 steps per radius from 0.001, 0.004, 0.016, 0.040 and a matched OPSD run |

Implementation defaults for unspecified settings are `--modules q_proj k_proj v_proj o_proj`,
`--weight-decay 0.01`, training `--max-new-tokens 10240` and `--seed 0`. The Qwen3-8B
reasoning run spans 3,413 optimizer updates across 64 episodes. Use `--save-steps`
with the cumulative step indices for episodes 16, 32 and 48 from your run schedule.
The final adapter is always saved. The paper gives no exact intermediate boundaries.

For the coefficient controls, use `--method tokenwise`, `--method fixed --alpha A` or
`--method linear --alpha A --alpha-end B`. Supply the calibrated coefficient or
schedule endpoints. `--system` replaces only the scoring instruction.

## Evaluate

```bash
kpt-eval --model Qwen/Qwen3-8B --revision "$REVISION" --adapter runs/kpt/step-3413 \
  --task math --data data/amc.jsonl --seed 0
```

Omit `--adapter` for the base model. Evaluation prints JSON to standard output.

- **Math** uses `problem` and `answer`. Math-Verify checks the last complete boxed
  final answer. Missing or malformed answers fail. The default is one matched-seed
  sample per query with a 10,240-token limit. Use `--samples 8` for Pass@8 or
  `--max-new-tokens 20480` for the longer budget.
- **Preference** uses `--task preference` with `prompt` or chat `messages`, plus
  `preferred` and `rejected` response strings. Each recorded response is teacher-forced
  without appending EOS. The evaluator computes the mean difference in per-token log
  probabilities and its sample standard error (Eqs. 10–11).
- **SATQuest** uses `--task satquest` with `dimacs`, `problem_type` (`SATSP` or `SATDP`)
  and optional `format` (default `math`). Greedy decoding and the
  [SATQuest verifier](https://github.com/sdpkjc/SATQuest) check binary assignments or decisions.
- **LogicSkills and LiveCodeBench** use `--task logic` (greedy) or `--task code`
  with `--verifier package.module:function`. Provide the benchmark's own `messages`
  or `prompt` and a trusted wrapper accepting `(row, completion)`. Return a boolean,
  including false for malformed output. Use the external [LogicSkills](https://github.com/brianrabern/LogicSkills)
  formal checker or the isolated LiveCodeBench execution harness. This package never
  executes generated programs itself.

## Fixed-prefix audits

Supply a JSON array of two answer-free paraphrases in `data/variants.json`.
The primary instruction is added automatically. All three views score the same
ordinary-prompt rollout for each development problem.

```bash
kpt-audit --model Qwen/Qwen3-8B --revision "$REVISION" --data data/split/dev.jsonl \
  --variants data/variants.json --seed 0
```

The sweep pools token KL by variant and selects the largest candidate below every
variant's raw KL. The exact paraphrases and aggregation details are configurable
inputs or implementation choices. Run separately with `--posthoc` on JSONL containing
`problem` and `response` for reference-token gains. This mode skips selection.
[Audit utilities](kpt/audit.py) also compute policy KL, entropy retention and cosine
distance for paired style embeddings, including the trailing eight-episode average.
