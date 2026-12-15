# AdkACoPP: Attribute-Adaptive k-Anonymity for Rank-Based Synthetic Data Generation

Code, data and result files for the MSc thesis of **Emmanuel Nana Kwame Adom** (Department of Computer Science, Kwame Nkrumah University of Science and Technology; supervisor: Prof. Frimpong Twum). The thesis extends the controlled-permutation synthetic-data method of Domingo-Ferrer, Muralidhar and Martinez (2025) so that the block size k can differ between attributes.

Everything here is Python; there is no compiled code. Random seeds are fixed in the scripts, so reruns reproduce the files in `results/`.

## Layout

| Folder | Contents |
|---|---|
| `src/` | All scripts and modules (see below) |
| `data/` | Five real public tables used for the real-table settings; see `data/README.md` for the sources and for the files you must add yourself |
| `out/` | Output folder for reruns; also holds `model_coefs2.npy`, the two fitted error-model coefficients used by the final forms |
| `results/` | The result files behind the tables and figures of Chapter 4 (CSV and JSON) |

## Installation

```
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
```

Python 3.9 or later. **Run every script from the repository root** (the folder that contains `src/`, `data/` and `out/`), for example `python src/final3_confirm.py`.

## Main modules

| File | Role |
|---|---|
| `src/perm.py` | Core routines: the base paper's controlled permutation (Algorithms 1 to 3 of the paper), the entropy and rank-error measures (UM, U, CM3, CPE), the importance score and the tertile allocations (Ad-k, CP-Perm, random, reverse) |
| `src/model_lib2.py` | Error model and the model-derived block-size search (Algorithm 3.2 of the thesis) |
| `src/final2.py`, `src/final3.py` | Final forms of Ad-k (`alloc_final`) and CP-Perm (`alloc_cpfinal`) with their evaluation drivers |
| `src/final_metrics.py` | Evaluation at equal mean entropy: pair-weighted rank error, attacks (attribute inference, membership, linkage), CM3 |
| `src/experiments.py` | Dataset loading and one-generation helper used by the other scripts |
| `src/adkacopp.py` | Early object-oriented prototype of the two algorithms. It is kept for reference and is not used by the reported experiments |

## Reproducing the chapter 4 results

| Stage | Scripts | Output |
|---|---|---|
| Faithful implementation of the base method and validation | `validate_json.py`, `attacks_faithful.py`, `alpha_sweep_faithful.py` | `results/validation.json`, `results/attacks_faithful.csv`, `results/alpha_sweep_faithful.csv` |
| Development runs (tertile forms, nine datasets, controls) | `experiments.py`, `balanced3.py`, `balanced3_orig.py`, `analyze_rank.py`, `random_analyze.py` | `results/rank_datasets*.csv`, `results/rank_sim.csv` |
| Equal-utility and cost checks | `equal_utility.py`, `extra_runs.py` | `results/final_tests/equal_utility.csv`, `results/runtime.csv`, `results/uniform_curve.csv` |
| Error model and final forms (design set) | `model_calib2.py`, `model_run2.py`, `derived_run.py`, `final2_design.py`, `final3_design.py` | `results/extension_model/`, `results/final_tests/final*_design*.csv` |
| Confirmation set (105 settings) | `final_run.py`, `final2_confirm.py`, `final3_confirm.py`, `final_run_random.py`, `final_analyze.py`, `final2_analyze.py` | `results/final_tests/final*_confirm*.csv`, `final_metrics*.csv` |
| Privacy non-inferiority | `privacy_noninf.py` | `results/privacy_noninf*.csv` |
| Dose-response simulation | `dose_run.py`, `dose2_run.py`, `dose_analyze.py`, `dose_numbers.py` | `results/final_tests/dose*.csv`, `dose_final.json` |
| Numbers and figures for the thesis | `make_numbers.py`, `figs_new.py`, `figs_final.py`, `make_data.py` | `out/final_numbers.json`, `out/figs/` |

Some of the scripts load one another by file name (for example `final2.py` reads `experiments.py`), so keep them together in `src/`. A full rerun of the confirmation set is long (hours, depending on the machine); one table with one seed takes seconds.

## Quick check

```python
import sys, numpy as np
sys.path.insert(0, "src")
import final2
from perm import mean_entropy

rng = np.random.default_rng(3); n = 800
f = rng.standard_normal((n, 1))
X = np.column_stack([f[:, 0] * 0.9 + rng.standard_normal(n) * 0.4 for _ in range(4)]
                    + [rng.standard_normal(n) for _ in range(4)])
ks = final2.alloc_final(X, 5)          # reference block size 5
print(ks, mean_entropy(ks))            # block sizes per attribute, at about the uniform mean entropy
```

## Citation

If you use this code, please cite the thesis: Adom, E. N. K. (2027). *AdkACoPP: Attribute-Adaptive k-Anonymity for Rank-Based Synthetic Data Generation*. MSc thesis, Kwame Nkrumah University of Science and Technology, Kumasi, Ghana.

## Licence

MIT (see `LICENSE`). The five included data tables keep the licences of their original sources.
