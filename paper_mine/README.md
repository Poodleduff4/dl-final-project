# Paper draft

Based on the IEEE conference template (version 6/27/2024) in `../conference-latex-template/`. References use the IEEEtran BibTeX style from `../IEEEtranBST2/`.

- **Build:** `latexmk -pdf main.tex`.
- **Template files:** `IEEEtran.cls`, `IEEEtran.bst` and `IEEEabrv.bib` are local copies taken from those template folders. They take precedence over the TeX installation, so the folder builds the same way on Overleaf or a submission system.
- **Sections:** each section is in its own file under `sections/`.
- **References:** go in `refs.bib`. The `IEEEtranBSTCTL` entry at the top enforces IEEE's author rule: list every author unless there are more than 6, in which case use "first author et al.".
- **Template rules:**
  - No math, symbols or footnotes in the title or abstract.
  - Sub-titles are not captured by IEEE Xplore.
  - `hyperref` is not part of the template. Comment it out if the venue's PDF checker rejects link annotations.
- **Figures:** read directly from `../runs/dino_vits/viz/` and `../runs/dino_vits/ft/viz/` via `\graphicspath`. Copy them into `figures/` before submitting.
- **Drafting markers:** `\todo{}` (red) and `\note{}` (blue) mark unfinished parts. Remove the macros before submission.
- **Numbers:** taken from `../runs/results.jsonl` and `../Experiment Log.md`.
