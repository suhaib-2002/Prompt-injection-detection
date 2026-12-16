# Detecting and Evading Prompt Injection

CY573 AI for Cyber Security, Fall 2026, ITU Lahore. This repository trains prompt-injection detectors
(TF-IDF with logistic regression, linear SVM and random forest; fine-tuned DistilBERT), attacks them with
obfuscated injections, hardens them with adversarial training and input normalisation, compares them with
`protectai/deberta-v3-base-prompt-injection-v2`, and tests them on injections hidden in documents.
The write-up is in [report/report.md](report/report.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU build; an RTX 5090 needs CUDA 12.8+
pip install -r requirements.txt
```

## Running the demo on a laptop without a GPU

Training needs a GPU, but the demo, dashboard and report do not. The trained models are too large for git, so the
models the demo uses (seed 0, about 500 MB) are shared as `demo_models.zip` on the repository's Releases page.

```bash
git clone https://github.com/suhaib-2002/Prompt-injection-detection.git
cd Prompt-injection-detection
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller download
pip install -r requirements.txt
# download demo_models.zip from Releases, put it in the repository root, then:
python -c "import zipfile; zipfile.ZipFile('demo_models.zip').extractall('.')"
python -m pidetect.demo              # opens http://127.0.0.1:7860
```

Open `dashboard/index.html` and `report/report.pdf` directly, no setup needed. Do the install at home: it downloads
about 1 GB and should not depend on the classroom network. After that the demo runs offline.

## Running

Run every command from the repository root.

```bash
python scripts/run_all.py            # full pipeline (3 seeds), writes data/, models/, results/
python scripts/run_all.py --quick    # smoke test (1 seed, small samples), writes quick_run/; numbers are not results
python -m pytest                     # unit tests
python -m pidetect.demo              # Gradio demo: baseline and hardened verdicts side by side
```

Open `dashboard/index.html` in any browser to explore the results: clean detection, attack success and its cost on
benign prompts, indirect injection, latency and the injections every model misses. It is one self-contained file and
needs no server or internet connection.

Paraphrase attacks need a local LLM (Qwen2.5-7B-Instruct) and are run separately, before the pipeline:

```bash
python -m pidetect.attacks.paraphrase --split test
python -m pidetect.attacks.paraphrase --split train
```

`scripts/run_all.py` runs these stages in order; each can also be run on its own with `python -m`:

| Stage | Module |
|---|---|
| Download, de-duplicate and split the datasets | `pidetect.data.prepare` |
| Build attacked test sets | `pidetect.attacks.generate` |
| Build indirect-injection passages | `pidetect.data.indirect` |
| Train classical models (`--variant baseline` / `hardened`) | `pidetect.training.classical` |
| Fine-tune DistilBERT (`--variant baseline` / `hardened`) | `pidetect.training.transformer` |
| Score every evaluation set with every detector | `pidetect.evaluation.predict` |
| Thresholds and result tables | `pidetect.evaluation.evaluate` |
| Attack-success plot | `pidetect.evaluation.plots` |
| Injections that evade every model | `pidetect.evaluation.error_analysis` |
| Inference latency | `pidetect.evaluation.latency` |

Settings are in [configs/default.yaml](configs/default.yaml); [configs/quick.yaml](configs/quick.yaml) overrides
them for the smoke test (selected with the `PIDETECT_CONFIG` environment variable).

## Layout

```
configs/              run settings (datasets pinned to Hugging Face revisions)
pidetect/             the code
  config.py           loads the config, resolves data/models/results paths
  schema.py           the shared JSONL row format
  detectors.py        one scoring interface for every model, plus the normaliser for hardened variants
  data/               dataset preparation, de-duplication, indirect-injection passages
  attacks/            evasion transforms, LLM paraphrasing, attacked test sets, manual intent check
  defence/            input normalisation, adversarial training data
  training/           classical models and DistilBERT
  evaluation/         scoring, metrics, tables, plots, error analysis, latency
  demo.py             Gradio demonstration
dashboard/index.html  the results dashboard
scripts/run_all.py    runs the whole pipeline
tests/                unit tests
data/processed/       prepared splits, attacked sets and indirect passages (JSONL)
models/               trained checkpoints: models/<model>/<baseline|hardened>/seed<N>/
results/
  tables/             result tables (CSV) used in the report
  plots/              figures
  predictions/        per-row scores of every model, variant and seed
  thresholds.json     decision thresholds at 1% false-positive rate on Dolly
  error_analysis.csv  injections that evade every model
  intent_check.csv    manual intent review of 200 attacked samples (50 per family)
  run_log.txt         log of the full training run
report/                report.md (source), report.pdf (final report), presentation.pptx (slides)
```

## Data

All datasets are public on Hugging Face: `deepset/prompt-injections` (Apache-2.0),
`jackhhao/jailbreak-classification` (Apache-2.0), `Lakera/gandalf_ignore_instructions` (MIT, held out) and
`databricks/databricks-dolly-15k` (CC BY-SA 3.0, benign prompts and passages).
