# Stat 841 Project
[![Python](https://img.shields.io/badge/3.9%2B-007EC6?style=for-the-badge&label=python)](https://www.python.org/downloads/)

Code artifact for the project

<br>


## Authors

| Name | Student ID | Email |
| --- | --- | --- |
| Alex Au | 20887300 | a32au@uwaterloo.ca |
| Hoang Viet Truong | 21282923 | hvtruong@uwaterloo.ca |
| Hamza Jamil | 21176059 | h9jamil@uwaterloo.ca |

<br>

## Requirements
- [Python (version 3.9 and up)](https://www.python.org/downloads/)

<br>

## Setup
Navigate to the folder where this README is located and install the required dependencies specified at [requirements.txt](requirements.txt)
by running:

```bash
python3 -m pip install -r requirements.txt
```

On Windows, use `py` or `python` in place of `python3` if `python3` is not found.

<br>

## Layout
- The [project1_label_audit/src](project1_label_audit/src/) folder contains the source code
- The [project1_label_audit/data](project1_label_audit/data/) folder contains the data needed
- The **results** folder (created when the program runs) contains the output of each run: the figures (`fig1` to `fig5`) and `stats.csv`, a table of the data in the figures

<br>

## How to Run
Run `run_p1.py` with the necessary command arguments. See [Examples](#examples) for some simple ways to run the code, and [Command Arguments](#command-arguments) for all the arguments you can supply.

<br>


## Examples

### Reproduce the results in the report (official data, test split):

```bash
python3 run_p1.py --split test -r error_score evc_platt_nocw jecv-bayesian EVLC
```

The results are written to `results/project1_test_compare`. The folder contains the required figures in the report as well as a table for the numeric values of the figures in a file named `stats.csv`

<br>

### Other examples:

List the available datasets and strategies:

```bash
python3 run_p1.py -l
```

Run one strategy on the official data (development split):

```bash
python3 run_p1.py -r evc_raw_nocw
```

Compare several strategies on the official data:

```bash
python3 run_p1.py -r evc_raw_nocw evc_platt_nocw jecv-bayesian
```

Run on the official test split:

```bash
python3 run_p1.py --split test -r evc_raw_nocw
```

Run on newly generated synthetic data, using 10 independent draws:

```bash
python3 run_p1.py -d synthetic --draws 10 -r evc_raw_nocw
```

Choose the output folder:

```bash
python3 run_p1.py -r evc_raw_nocw -o results/my_run
```

<br>
<br>

## Command Arguments
```
usage: run_p1.py [-h] [-d ID] [-r ID [ID ...]] [-p str] [--plot | --no-plot] [-o Path] [-l]
                 [--split {development,test}] [--seed {841,842,843}] [--n-train int] [--n-val int]
                 [--n-feat int] [--minority float] [--n-test int] [--flip0 float] [--flip1 float]
                 [--scenarios {asymmetric,boundary} [{asymmetric,boundary} ...]] [--budgets int [int ...]]
                 [--draws int] [--start-seed int] [--workers int]

Run Project 1 (label auditing) with chosen review-ranking strategies on chosen data,
and plot the results.
Data with the supplied runner: the supplied baselines run alongside each strategy (its rows
are labelled "student"). Other data: every method gets its quota control and the reference
strategy (error_score) always runs.

optional arguments:
  -h, --help            show this help message and exit
  -d ID, --data ID      id of the registered dataset (default: official):
                          id               [source] description  (settings)
                          official         [project] The supplied project data, run through the supplied runner (p1.py).  (split=development, seed=None)
                          synthetic        [generator] The project's generator (prepare_data.p1) with chosen settings.  (n_train=2000, n_val=200, n_feat=8, minority=0.15, n_test=20000, flip0=0.04, flip1=0.35)
  -r ID [ID ...], --rankAlgo ID [ID ...]
                        one or more registered strategy ids (default: "dummy" with the supplied
                        runner, every strategy but the placeholder otherwise):
                          id               [algorithm] description  default params
                          dummy            [dummy] Placeholder: reviews points in index order (0, 1, 2, ...).
                          random           [baseline] Runner baseline: random permutation seeded by the dataset seed.
                          uncertainty      [baseline] Runner baseline: smallest |p_oof - 0.5| first.
                          error_score      [baseline] (reference) Runner baseline: largest P(wrong) from p_oof first.
                          hybrid_g01       [hybrid] Fine tuned plan of P(wrong)^alpha * boundary proximity^beta, gamma=0.1 (pooled best).  {'alpha': 0.9, 'beta': 0.1}
                          hybrid_g04       [hybrid] Fine tuned variant, gamma=0.4 (best under boundary noise).  {'alpha': 0.6, 'beta': 0.4}
                          evc_raw_cw       [evc] plain Koh & Liang, raw P(wrong) * max(influence Delta val-loss, 0), with class-weight term.  {'pwrong': 'raw', 'classWeightTerm': True, 'clip': True}
                          evc_platt_cw     [evc] Koh & Liang, with Platt-calibrated P(wrong) from the clean validation labels.  {'pwrong': 'platt', 'classWeightTerm': True, 'clip': True}
                          evc_raw_nocw     [evc] Koh & Liang without class-weight term.  {'pwrong': 'raw', 'classWeightTerm': False, 'clip': True}
                          evc_platt_nocw   [evc] Koh & Liang, Platt-calibrated P(wrong), no class-weight term (batch-aware choice).  {'pwrong': 'platt', 'classWeightTerm': False, 'clip': True}
                          evc-v-only       [evc] Correction-value-only ablation.  {'score_method': 'v-only'}
                          evc-oof          [evc] Independent OOF expected correction value.  {'score_method': 'product', 'probability': 'oof'}
                          evc-bayesian     [evc] Independent Bayesian expected correction value.  {'score_method': 'product'}
                          jecv-oof         [evc] Joint OOF expected correction value.  {'score_method': 'joint', 'probability': 'oof', 'max_budget': 100}
                          jecv-bayesian    [evc] Joint expected logit correction.  {'score_method': 'joint', 'max_budget': 100}
                          ds-jecv-oof      [evc] Distribution-smoothed OOF joint correction.  {'score_method': 'distribution-smoothed-joint', 'probability': 'oof', 'max_budget': 100, 'n_nodes': 32}
                          ds-jecv-bayesian [evc] Distribution-smoothed joint expected correction value.  {'score_method': 'distribution-smoothed-joint', 'max_budget': 100, 'n_nodes': 32}
                          EVLC             [evc] Exact refit (student_1.py): raw P(wrong) * validation-loss drop from refitting with each label flipped; one refit per training point
  -p str, --param str   strategy parameter as KEY=VALUE, repeatable, applied to every chosen strategy (e.g. -p alpha=2)
  --plot, --no-plot     draw the five figures: BA (+ gain), class recalls, wrong labels found, paired BA, runtime (default: True)
  -o Path, --output Path
                        output folder (default: results/project1_<split>_<id> with the supplied runner,
                        results/project1_runs/<data settings>_<run hash> otherwise)
  -l, --list            list the datasets and strategies and exit

data settings (each applies only to the datasets listed with it):
  --split {development,test}
                        evaluation split; "test" is the final, one-time evaluation (default development) [official]
  --seed {841,842,843}  run one seed for debugging (default all) [official]
  --n-train int         training rows (noisy labels) (default 2000) [synthetic]
  --n-val int           clean validation rows (default 200) [synthetic]
  --n-feat int          features (synthetic needs >= 3) (default 8) [synthetic]
  --minority float      minority-class (class 1) rate (default 0.15) [synthetic]
  --n-test int          test rows (default 20000) [synthetic]
  --flip0 float         asymmetric noise: flip rate of true class 0 (default 0.04) [synthetic]
  --flip1 float         asymmetric noise: flip rate of true class 1 (default 0.35) [synthetic]

run options (data not evaluated by the supplied runner):
  --scenarios {asymmetric,boundary} [{asymmetric,boundary} ...]
                        noise mechanisms (default: both)
  --budgets int [int ...]
                        review budgets; 0 is always added (default: 25 50 100)
  --draws int           independent draws (default 30)
  --start-seed int      first seed (default 10000)
  --workers int         parallel processes (default 6)
```
