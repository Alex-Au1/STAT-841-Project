STAT 841 FINAL PROJECTS, FALL 2026
Release 2.0, 17 October 2026

Read the project descriptions, report guidance and rubric on the course project page:
https://stat841-fall2026-projects.aghodsib.chatgpt.site/
This release replaces the earlier missing starter archive. Its exact data,
splits and settings are defined here and in prepare_data.py. Do not mix
outputs from a previous release with these benchmarks.

QUICK START
1. Extract the whole ZIP. Keep the folder structure.
2. Open a terminal in STAT841_Projects_Fall2026_v2.
3. Run: python -m pip install -r requirements.txt
4. Run: python verify.py
5. Choose a project (replace 1 by 2, 3, 4 or 5):
     python run.py --project 1 --split development
     python make_figures.py --project 1 --split development
6. Implement the function(s) in that project's student.py, then run:
     python run.py --project 1 --split development --include-student
7. Save your final code and settings before the final evaluation:
     python run.py --project 1 --split test --include-student

The theory route in Project 5 does not require --include-student.
Every baseline runs without implementing student.py. Unimplemented student
functions deliberately fail when --include-student is requested.
Use --output PATH to keep runs separate. A reused output folder overwrites
files with matching names. Keep a separate folder for each ablation.
--seed 841 runs one realization for debugging, except P3 has one fixed subject
split. Omit --seed for final comparisons. Reference development outputs are
included; timing will vary across machines.

GOOGLE COLAB
Open START_HERE.ipynb in Colab. Its first cell asks you to upload this ZIP.
Run the setup and development cells. CPU is sufficient; a GPU is unnecessary.
The notebook can download the results folder when you are finished.
Prepared public and synthetic data are included. No data account is needed.

DATA AND INFORMATION RULES
Every feature matrix stores observations in columns. Transpose only at
scikit-learn interfaces, as the supplied code does.
P1: clean training labels in *_oracle.npz are evaluator-only. Each review,
including a correct label, costs one unit. Hooks receive no oracle labels.
P2: predict batch t, reveal 30 labels from batch t, update for batch t+1.
P3: final test people never train models, preprocessing, or acquisition rules.
The decision uses one accelerometer observation, never its gyroscope values.
P4: final calibration labels support only a procedure fixed during development.
The Gaussian population calculation and independent test estimates are
evaluation-only. Population parameters must not select your certified rule.
P5: full-kernel diagnostics are evaluation-only unless explicitly charged
to a method that uses them. The full classifier is a reference, not ground truth.

Files are transparent for reproducibility; the folder structure is not an
access-control system. Reading hidden outcomes inside a policy violates the
experimental protocol even though the file is physically present.

WHAT IS SUPPLIED
prepare_data.py: exact generation/preparation of all benchmark files.
common.py, p1.py ... p5.py, run.py: classifiers, baselines and evaluations.
project*/student.py: documented implementation hooks.
make_figures.py: basic plots from machine-readable results.
verify.py: integrity, partitions, audit streams and mathematical consistency.
SPECIFICATIONS.txt: exact fixed settings and definitions.
DATA_SOURCES.txt: attribution and original source links.
data_provenance.json and MANIFEST.json: source and file checksums.
reference_results/: completed baseline development runs.
environment_tested.txt: versions used for release verification.

The supplied diagrams, tables and baseline outputs are starting tools. Your
contribution is the justified method or analytical investigation, the decisive
comparison, and the interpretation specified on the project page.
