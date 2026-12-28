# Refined final presentation (v4)

| File | Content |
|---|---|
| `FPGA_Transformer_Final_Presentation_Refined.pptx` / `.pdf` | 30 main + 25 backup slides (B1–B25), Persian notes on every slide |
| `PRESENTER_SCRIPT_FA.md` | Persian script with per-slide word counts and timing (generated from `build/notes_v4.py`) |
| `DEFENSE_QUESTIONS_FA.md` | 40 likely questions with evidence-based answers (36 from v3, updated; 12b and 37–39 new) |
| `SLIDE_EVIDENCE_MAPPING.md` | every evidence entry → file, line, branch/commit (generated; 113 rows, 0 unresolved) |
| `FINAL_REFINEMENT_REPORT.md` | v3 → v4 change log, audit results, counts and duration, uncertainties, decisions, QA limits |
| `VISUAL_QA_REPORT.md` | technical, visual and readiness passes; residual items |
| `render/pass1/`, `render/pass2/`, `render/final/` | PNG of every slide per pass; `render/contact_sheet_{main,backup}.png` |
| `assets/` | template copy; archived HLS reports of the vote core (with SHA-256) |
| `derived/` | vote metrics derived from recorded board outputs |
| `build/` | `build_v4.py`, `kit.py`, `notes_v4.py`, `make_docs.py`, `derive_vote_metrics.py`, `sheets.py`, `render.ps1`, `export_pdf.ps1` |

Rebuild from the repository root (needs `python-pptx` and Pillow; PowerPoint for rendering):

```bash
python docs/presentation_final_v4/build/build_v4.py     # .pptx + build/slide_meta.json
python docs/presentation_final_v4/build/make_docs.py    # evidence mapping + Persian script
powershell -File docs/presentation_final_v4/build/render.ps1 -deck <abs .pptx> -outdir <abs dir>
powershell -File docs/presentation_final_v4/build/export_pdf.ps1 -deck <abs .pptx> -pdf <abs .pdf>
python docs/presentation_final_v4/build/sheets.py <png dir> <prefix>
```

Before the defense, replace the photo placeholder on slide 20.

Earlier versions in `docs/presentation_final_v2/` and `docs/presentation_final_v3/` are unchanged.
