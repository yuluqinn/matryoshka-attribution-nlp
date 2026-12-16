# Does the Optimizer Choose the Circuit? Optimizer Robustness of Matryoshka Attribution

Course project for **CS 599 at Boston University** by **Yulu Qin and Yuqi Tu** (equal contribution).

[Matryoshka Attribution](https://arxiv.org/abs/2609.25518) (MAttr) finds a circuit in a language model by
*training* one importance score per component with gradient descent, so the optimizer is a design
choice. Its authors show that the benchmark score is stable across seeds and similar for SGD and Adam,
but not whether the same components are selected. We ask: **with the model and task fixed, how much do
the selected components depend on the seed, the optimizer and the learning rate?**

This repository is a fork of the MAttr codebase. Our additions are listed [below](#what-we-added);
the original README is kept in [`MATTR_README.md`](MATTR_README.md).

## Findings

We train MAttr on indirect-object identification (IOI) from [MIB](https://arxiv.org/abs/2504.13151)
with ten optimizer settings and 20 seeds on GPT-2 small, Qwen2.5-0.5B and Qwen2.5-7B (620 runs in
total), and measure a change of setting by the components that differ *beyond* those that already
differ between two seeds.

1. **The seed sets the noise floor.** A new seed changes about one component in ten of a 10% circuit,
   in all three models.
2. **The optimizer adds little to it.** Changing the optimizer adds at most 3.3% of the circuit (at most
   45% of the seed noise), mainly between Adam and SGD or Muon. The two values of Adam's ε never differ
   detectably.
3. **The learning rate matters more.** Larger steps make seeds disagree more, and a learning rate that
   trains poorly (Adam at 0.01) changes the circuit two to seven times more than the largest optimizer
   gap.
4. **The optimizers rank the input embedding differently.** At small steps SGD and Muon put it near the
   top (median rank 2–3) and Adam does not (6–12.5), which decides the smallest circuits. Large SGD and
   Muon steps push it out of the 20% circuit in 15 of 200 GPT-2 runs, whose circuits then fail
   completely.
5. **At 7B**, seeds agree less than in the small models at most circuit sizes. Training ten times
   longer stabilizes only the smallest circuits and changes each seed's circuit more than a new seed
   does.

## Experimental design

| | |
|---|---|
| Task and data | IOI from MIB (`mib-bench/ioi`): train on the training split, one example per step; evaluate on the validation split (the first 1,000 examples for Qwen2.5-7B) |
| Models | GPT-2 small (157 scored nodes), Qwen2.5-0.5B (361), Qwen2.5-7B (813): every attention head, every MLP and the input embedding |
| Recipe | the paper's node-level recipe: soft top-k with temperature 0.5, uniform k, 500 steps, interchange patching, input node scored |
| Settings | SGD at lr {1, **3**, 10}; Adam ε=1e-8 at {0.01, **0.05**, 0.2}; Adam ε=1e-2 at **0.05**; Muon at {0.3, **1**, 3}. Bold: the base learning rate at which optimizers are compared |
| Seeds | the same 20 for every setting: 42–51 (Yuqi) and 10000–10009 (Yulu) |
| Training length | on Qwen2.5-7B, Adam at lr 0.05 also for 5,000 steps with the same seeds |
| Metrics | CPR and faithfulness from MIB's own evaluator; Jaccard overlap of the top-k sets, compared within and across settings with 90% bootstrap intervals |
| Compute | one NVIDIA L40S per run: about 12.5, 23 and 45 min for GPT-2, Qwen2.5-0.5B and Qwen2.5-7B; about 285 GPU-hours in total |

## Results in this repository

Every number in the report comes from the tables committed under [`reports/optim/`](reports/optim/),
so the report's figures and tables can be rebuilt without a GPU (see [step 5](#5-the-reports-figures-and-tables)).

| Directory | Runs | Contents |
|---|---|---|
| [`reports/optim/pilot/`](reports/optim/pilot/) | 18 Adam seeds on GPT-2 and Qwen2.5-0.5B | the seed-variance pilot of the midway report |
| [`reports/optim/lr/`](reports/optim/lr/) | 400: all ten settings on GPT-2 and Qwen2.5-0.5B | `perf.csv` (CPR and faithfulness per run), `circuits.csv` (the full ranking of every run), `compare.csv` (every pair of settings), seed-variance tables |
| [`reports/optim/big/`](reports/optim/big/) | 40: Qwen2.5-7B, Adam at lr 0.05, 500 and 5,000 steps | the same, plus `steps_500_vs_5000.csv` |
| [`reports/optim/biglr/`](reports/optim/biglr/) | 200: all ten settings on Qwen2.5-7B (180 new runs and the 20 Adam runs of `big/`) | the same as `lr/` |

Each directory has a README that explains its files and reports its main tables.

## What we added

| Path | What it is |
|---|---|
| [`scripts/optim/`](scripts/optim/) | The study: settings and seeds (`configs.py`), job lists and the SGE launcher (`make_manifest.py`, `launch/array.qsub`), per-run records (`record_run.py`), and the analysis (`summarize.py`, `overlap.py`, `seed_variance.py`, `regime.py`, `make_report_figures.py`). Its [README](scripts/optim/README.md) documents the conventions and how we ran it on BU's SCC cluster |
| [`src/matryoshka_attribution/muon.py`](src/matryoshka_attribution/muon.py) | Muon for the score vector (wired in through `trainer.py`). On one 1×N row it reduces to momentum with a normalized step |
| [`scripts/mib/eval_mib.py`](scripts/mib/eval_mib.py) | New options: `--optimizer {adam,sgd,muon}`, `--adam-eps`, `--muon-block`, `--snapshot-every`, `--eval-examples`, and the `qwen2.5-7b` model |
| [`tests/test_optim.py`](tests/test_optim.py) | CPU tests for the above |
| [`reports/optim/`](reports/optim/) | The results (above) |

## Reproducing the results

### 1. Install

We use [`uv`](https://docs.astral.sh/uv/). `scripts/setup.sh` clones the pinned fork of the MIB
circuit-track code into `deps/`, installs the environment and runs a smoke check that needs no model.

```bash
git clone https://github.com/yuluqinn/matryoshka-attribution-nlp.git
cd matryoshka-attribution-nlp
bash scripts/setup.sh
```

### 2. Data and models

Nothing needs to be downloaded by hand. On the first run, the IOI data is downloaded from the Hugging
Face dataset [`mib-bench/ioi`](https://huggingface.co/datasets/mib-bench/ioi) (10,000 training,
10,000 validation and 1,000 test examples; we do not use the test split), and the models from the
Hugging Face Hub (`gpt2`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-7B`). None of them is gated, so no token
is needed. To download everything in advance, for example for compute nodes without internet access:

```bash
uv run python -c "from datasets import load_dataset; load_dataset('mib-bench/ioi')"
uv run python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('gpt2', 'Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-7B')]"
```

### 3. One run

One setting and one seed, for example SGD at lr 3, seed 42, on GPT-2:

```bash
uv run python scripts/mib/eval_mib.py --model gpt2 --task ioi \
  --optimizer sgd --lr 3 --seed 42 --steps 500 \
  --k-schedule uniform --masking topk --mode iso --include-input \
  --train-split train --split validation --snapshot-every 50 --no-wandb \
  --output results/optim/node/sgd_lr3/s42
```

The output directory must be `results/optim/node/<setting>/s<seed>`: the analysis reads the setting
from it. The other settings change only these options:

| Setting | Options |
|---|---|
| `sgd_lr{1,3,10}` | `--optimizer sgd --lr {1,3,10}` |
| `adam8_lr{0.01,0.05,0.2}` | `--optimizer adam --adam-eps 1e-8 --lr {0.01,0.05,0.2}` |
| `adam2_lr0.05` | `--optimizer adam --adam-eps 1e-2 --lr 0.05` |
| `muon_lr{0.3,1,3}` | `--optimizer muon --muon-block all --lr {0.3,1,3}` |
| Qwen2.5-0.5B | `--model qwen2.5` |
| Qwen2.5-7B | `--model qwen2.5-7b --eval-examples 1000 --batch-size 4` (we used a 48 GB L40S) |
| 5,000 steps | `--steps 5000`, with the output in `results/optim/node/adam8_lr0.05_steps5000/s<seed>` |

`--snapshot-every 50` saves the scores every 50 steps, for the training trajectories of
`seed_variance.py`. `--no-wandb` turns off Weights & Biases logging, which is on by default.

### 4. All runs

The ten settings × 20 seeds of one model, as a plain loop:

```bash
declare -A FLAGS=([sgd]="--optimizer sgd" [adam8]="--optimizer adam --adam-eps 1e-8"
                  [adam2]="--optimizer adam --adam-eps 1e-2" [muon]="--optimizer muon --muon-block all")
for setting in sgd_lr1 sgd_lr3 sgd_lr10 adam8_lr0.01 adam8_lr0.05 adam8_lr0.2 adam2_lr0.05 \
               muon_lr0.3 muon_lr1 muon_lr3; do
  arm=${setting%%_lr*}; lr=${setting##*_lr}
  for seed in $(seq 42 51) $(seq 10000 10009); do
    uv run python scripts/mib/eval_mib.py --model gpt2 --task ioi ${FLAGS[$arm]} --lr $lr \
      --seed $seed --steps 500 --k-schedule uniform --masking topk --mode iso --include-input \
      --train-split train --split validation --snapshot-every 50 --no-wandb \
      --output results/optim/node/$setting/s$seed
  done
done
```

On an SGE cluster, `scripts/optim/make_manifest.py <phase>` writes the same runs as job lists and
`scripts/optim/launch/array.qsub` runs them; [`scripts/optim/README.md`](scripts/optim/README.md)
describes the phases. Its paths and project name are set for BU's SCC.

Then collect the runs and run the analysis (CPU only):

```bash
uv run python scripts/optim/record_run.py --rebuild    # one row per run: results/optim/circuits.csv
uv run python scripts/optim/summarize.py               # CPR and faithfulness per setting
uv run python scripts/optim/overlap.py compare         # GPT-2 and Qwen2.5-0.5B: every pair of settings
uv run python scripts/optim/overlap.py compare --models qwen2.5-7b
uv run python scripts/optim/seed_variance.py --model gpt2 --no-wandb \
  --seeds $(seq 42 51) $(seq 10000 10009)             # seed overlap by circuit size (Figure 1)
```

The analysis writes its CSVs to `results/optim/analysis/`; their committed copies are in `reports/optim/`.

### 5. The report's figures and tables

```bash
uv run python scripts/optim/make_report_figures.py
```

This reads only `reports/optim/` and writes Figures 1–3, Tables 1–3 and `numbers.txt` (every number
the report cites) to `results/optim/analysis/report/`.

## Citation

The method we study:

```bibtex
@article{arora2026matryoshkaattributionlearningattribute,
      title={Matryoshka attribution: Learning to attribute language model outputs to representations and weights},
      author={Aryaman Arora and Kirill Acharya and Nathan Hu and Yanzhe Zhang and Noah Goodman and Dan Jurafsky and Christopher Potts},
      year={2026},
      journal={arXiv:2609.25518},
      url={https://arxiv.org/abs/2609.25518},
}
```
