# MiniGrid DoorKey report

Compile `MiniGrid_Report.tex` with TeX Live. Run the command in this directory so LaTeX can find the figures and tables.

```sh
latexmk -pdf MiniGrid_Report.tex
```

The figures are included as vector PDFs. To regenerate them from the included analysis data, install NumPy and Matplotlib and run `python make_figures.py`.

The run evidence is in the separately delivered `MiniGrid_24GB_复跑证据.zip` (SHA-256 `a02ee4b6037c1358a7be0a93e788952ed95536a691971e0bd23852671c48d97b`). The per-seed and interval tables use its 24GB Linux metrics. The selected 8×8 trajectories and stage counts come from the original 24GB Linux runs verified in the same-seed audit.

Before submission, add the student IDs to the team members row and confirm the contribution record and AI-use disclosure in Appendix A. The [project README](../../README.md) lists the reproduction commands and evidence. Record the final submission revision or archive locator there.
