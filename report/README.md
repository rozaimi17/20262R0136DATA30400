# DATA304 report

- Author: **Student ID 2024320312**.
- Main LaTeX file: `report.tex`; bibliography: `references.bib`; locally generated case evidence: `review_clues.tex`.
- PDF output: `2024320312_report.pdf`.
- Verified length: **7 pages, including references**.
- Editable Overleaf bundle: `2024320312_report_sources.zip`.
- Uses the `acmsmall` layout from the assignment's [official ACM Small Standard Format template](https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw).
- The standard ACM fonts, page layout, headings and bibliography style are retained. The `nonacm` option removes sample journal/copyright metadata; the student ID replaces sample authors.
- The report covers the prediction method, framework figure, training objectives, Kaggle comparisons, ablations, success/failure case studies and the TA reproducibility note. The PDF and source ZIP are the current copies and are replaced in place when the report is updated.

## Compile

- In Overleaf, upload the source ZIP and choose `report.tex` as the main file. Use XeLaTeX if the project requests an engine choice.
- Locally, run `bash build.sh` with Tectonic or a TeX Live/MacTeX installation containing `latexmk` and `acmart`.
- Compilation uses the included `metrics.tex` and `review_clues.tex`; it does not train models, regenerate predictions or require the dataset.
- The delivered PDF was compiled with Tectonic 0.17.0 and the bundled `acmart` 1.83 class. A different TeX installation may change pagination slightly; check the eight-page limit after editing or recompiling.

## Evidence and score interpretation

- `evidence.json` contains checked scores, metadata, case-study ranks and numerical review-overlap diagnostics. It contains no review text.
- `generate_evidence.py` optionally refreshes that evidence from the complete project. Run it from the project environment with the existing data and saved artifacts; it is not required to compile the report.
- Concrete case clues are generated locally from literal intersections between review words and the two compared catalog titles. The generated paragraphs distinguish shared terms, terms present only in the gold title, and terms present only in the competitor title. Raw reviews and generated clue text are not returned to an external language model.
- The competition ablation compares saved 75/25 scores before adjustment with saved final rankings. It holds models, candidates and blend weights fixed, uses no test labels, and generates no new submission CSVs.
- Earlier best evaluated file: **0.7020 local / 0.72303 Kaggle**.
- Fresh full rerun: **0.7055 local / 0.72222 Kaggle**.
- The LTR public comparison is the evaluated LTR + fine-tuned cross-encoder pipeline. No standalone ranker-only public score is invented.
- The fresh standalone pairwise LTR result is 0.6500 locally, versus 0.6565 with its cross-encoder. Both fresh public results are unreported.
- A full retraining run may differ; the exact source of the observed numerical variation has not been isolated.
- Before final code submission, ensure the TA can access any required large trained-model/intermediate artifacts through actual download links in the project README. This report does not invent an artifact-sharing link or claim exact retraining reproduction of the best file.

## Review before submission

- Check the report against the final implementation and submitted Kaggle files.
- The course permits report-drafting assistance; the student remains responsible for the final content. Methods and scores in this report were checked against the project artifacts.
- The LaTeX source is editable, so references and wording can be revised without changing the pipeline.
- The revised report condenses historical runs, removes unused tree/review-spread experiments and file hashes from the prose, and keeps the required baseline comparisons and final-method ablations. Complete history remains in the project's `experiments.md`.
