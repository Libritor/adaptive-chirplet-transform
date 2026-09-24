SEEDED SYMMETRIC, REFINED ASYMMETRIC: RICHER CHIRPLET ATOMS AND EXACT GRADIENTS FOR IMPROVED EEG AND GRAVITATIONAL-WAVE RECONSTRUCTION
Vicol & Mann, University of Toronto -- ICASSP 2027 format (spconf.sty, 4 pages + references)

Overleaf: New Project -> Upload Project -> choose the zip. Main document: main.tex.
Compiler: pdfLaTeX (default). Bibliography runs automatically (BibTeX, IEEEbib.bst).
Local: pdflatex main && bibtex main && pdflatex main && pdflatex main (MiKTeX verified 2026-09-23).
Layout: content ends on page 4; page 5 carries references only (ICASSP 4+1 rule).

  main.tex         the paper
  numbers.tex      every number quoted in the text, as macros (generated -- do not edit)
  table_main.tex   Table 1 (generated)
  refs.bib         references
  figures/         fig_atoms, fig_fd, fig_pareto, fig_paired, fig_gw (PDF)
  reference_build.pdf   the PDF as built locally
  analysis/        make_paper.py and pinned_numbers.tex (see below)

REPRODUCING THE NUMBERS
numbers.tex, table_main.tex, fig_pareto.pdf and fig_paired.pdf are written by

    python paper/icassp2027/analysis/make_paper.py          # from the repository root
    python paper/icassp2027/analysis/make_paper.py --check  # diff against the committed files

from three result summaries:
  Set A  examples/muse_eeg_skew_replication_results.json
         from examples/muse_eeg_skew_replication.py --data <directory of Muse CSV files>
         (private consumer recordings; the script runs on any Muse CSV directory)
  Set B  analysis/pinned_numbers.tex
         the private consumer-Muse pool, run once on 2026-09-11; the recordings are not
         distributed, so its values are pinned and copied through unchanged
  Set C  examples/eegmmidb_skew_replication_results.json
         from examples/eegmmidb_skew_replication.py --ref-dir <clone of the reference ACT>
         PUBLIC: the script downloads PhysioNet EEGMMIDB through MNE on first use (about
         50 MB for the paper's 20 subjects) and runs every engine of Table 1, including the
         reference open-source ACT (git clone https://github.com/nishantkumar201/adaptive-chirplet-transform,
         git checkout 66e7fbd). About 15 minutes on 28 workers.
The per-epoch records the scripts leave under examples/output/ (ignored by git) feed fig_paired.
pinned_numbers.tex also carries the macros that come from other experiments (the 2026 family
search, the LIGO scripts, the Gram matrix and finite-difference sweep of Figs. 1c and 2); its
header says which. fig_atoms, fig_fd and fig_gw are committed as built.
