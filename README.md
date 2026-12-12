# CSE-Mem

Code and paper for **One Memory Does Not Fit All: The Winner's Curse in Self-Evolving Memory and Collective Self-Evolution**.

Self-evolving memory methods deploy one evolved memory program for every history. CSE-Mem (Collective Self-Evolution of Memory) instead
1. discovers **history niches** from history descriptors (Ward clustering + silhouette),
2. anchors each niche on the best of **16 classic memory mechanisms** expressed in a Unified Memory Search Space (UMSS), and
3. evolves each niche **in isolation** with an LLM designer, so a niche's elite is chosen only on its own search questions.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Core library. `memspace.py` (UMSS programs: stores, evidence sections, query tools, reasoning; build / retrieve / answer), `memprog.py` (program schema and library of 16 mechanisms), `memprog_search.py` (reflection search loop used per niche and by the single-program baselines), `memprog_eval.py`, `memspace_run.py`, `history_features.py` (history descriptors), pool builders (`build_pool_v2.py`, `build_diverse_pool.py`, `build_split_v3.py`, `build_musique_v3.py`, `add_beam_v3.py`). |
| `aec/` | LLM client package (OpenAI-compatible runner, fleet routing) used by `memspace.py`. |
| `crossing/` | Experiment pipeline of the paper. `r5_runner_20261208.py` runs CSE-Mem (niche discovery → library anchor → isolated per-niche reflection, 15 rounds) for search-set sizes 84/182/378 × 3 seeds; `r5_finalize_20261208.py` freezes the elites and scores the test set once; `r5_paper_manifest_20261211.py`, `r5_iteration_curves_20261212.py`, `r5_cluster_sensitivity_v2_20261208.py` produce the numbers in the paper; `r2_*`, `r3_*`, `score_*`, `baselines_v5r.py` produce baseline and ablation rows; `make_r5_*` and `build_diag_r18.py` draw the data figures; `build_paper_r4.sh` builds the ACL PDF. Cluster-operation helpers (GPU gates, reader leases, resume scripts) are kept because the runners import them. |
| `configs/memspace/` | Question-ID lists: search sets `u{84,182,378}-d{1,2,3}` (and 252), the search pool `v8-S`, and the test set `v8-R`. The reserved third split is not released. |
| `results/cse_mem_runs/` | Per-run frozen elites (`frozen-S.json`), test scores (`R-scores.json`), and per niche the anchor, search log, all candidate programs (`designs.jsonl`) and final program; plus the paper manifest, iteration curves, cluster-sensitivity and matched-anchor summaries. |
| `tests/` | Unit tests of the client / router utilities (`pytest`). |
| `paper/` | LaTeX sources of the ACL review version (`paper/acl/`) and the arXiv version (`paper/arxiv/`), editable figure sources, and compiled PDFs. |

## Requirements

Python ≥ 3.11 with `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `python-dateutil`, `json-repair`, `jsonschema`, `transformers`, `pytest`. The answer model is served through an OpenAI-compatible endpoint (vLLM in our runs) and the judge is `gpt-4o-mini`; set the endpoint and key through the environment / credential file read by `aec/openai_runner.py` — no keys are stored in this repository.

Some scripts import modules from the authors' cluster environment (`paretomem`, the PrisMem / M* reproduction adapters) and contain absolute paths (`/home/cks/...`, `/mnt/data2/...`) of the original runs; adjust them before running elsewhere.

## Data

The benchmark pools (LongMemEval, LoCoMo, PersonaMem, BEAM, HaluMem, 2WikiMultihopQA, MuSiQue) are not redistributed. The pool builders in `scripts/` reconstruct the question pool from the public releases; question IDs in `configs/` identify every search and test question.

## Building the paper

```
cd paper/acl   && pdflatex main_acl && bibtex main_acl && pdflatex main_acl && pdflatex main_acl
cd paper/arxiv && pdflatex main     && bibtex main     && pdflatex main     && pdflatex main
```
