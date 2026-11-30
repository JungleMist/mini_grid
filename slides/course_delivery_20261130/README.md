# MiniGrid DoorKey Presentation (`course_delivery_20261130`)

Synchronized presentation deck matching [`report/course_delivery_20261130/MiniGrid_Report.pdf`](../../report/course_delivery_20261130/MiniGrid_Report.pdf) and built directly on [`docs/AIAA4220 Project 3 Presentation Template.pptx`](../../docs/AIAA4220%20Project%203%20Presentation%20Template.pptx).

## Included Files

- `MiniGrid_Presentation.pptx` — Editable 16:9 PowerPoint presentation preserving the official HKUST(GZ) master slides, logos, gradient bars, slide numbers, and embedded speaker notes (`9` core slides for the 8-minute talk + `4` Q&A backup slides; template Slide 2 instructions removed).
- `MiniGrid_Presentation.pdf` — PDF export for submission and cross-platform preview.
- `speaker_notes.md` — Per-slide timing budget (`480 s` total across Slides 1–9 + `2 min` Q&A), speaker handoff plan, talking points, and traceability pointers.
- `build_slides.py` — Deterministic generator reading `report/course_delivery_20261130/` figures/CSVs/JSONs and `docs/AIAA4220 Project 3 Presentation Template.pptx`.

## Rebuild Command

Requires Python 3, TeX Live (`pdflatex`), Poppler (`pdftoppm`), and LibreOffice (`soffice`):

```sh
python3 slides/course_delivery_20261130/build_slides.py
```

## Pre-Submission Checklist

1. Append both team members' student IDs next to `Chenhui LIU` and `Junhang SU` on Slide 1 (and in `report/course_delivery_20261130/MiniGrid_Report.tex`).
2. Confirm final team sign-off on the contribution statement and Generative-AI disclosure (Slide 9, Slide 13, and Report Appendix A).
3. Note during rehearsal: the 58-second recorded video (`videos/course_demo_20261115/MiniGrid_DoorKey_Demo.mp4`) was rendered from the earlier historical cohort (`seed 0`, resets `20000` & `20008`), whereas the slide figures and tables report the audited 24GB Linux runs (`MiniGrid_24GB_复跑证据.zip`, SHA-256 `a02ee4b6037c1358a7be0a93e788952ed95536a691971e0bd23852671c48d97b`).
