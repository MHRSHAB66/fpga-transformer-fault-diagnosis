# Revised final presentation (v3)

| File | Content |
|---|---|
| `FPGA_Transformer_Final_Presentation_Revised.pptx` / `.pdf` | 32 main + 23 backup slides, Persian notes on every slide |
| `PRESENTER_SCRIPT_FA.md` | Persian script with per-slide timing (generated from `build/notes_v3.py`) |
| `DEFENSE_QUESTIONS_FA.md` | 36 likely supervisor questions with evidence-based answers |
| `SLIDE_EVIDENCE_MAPPING.md` | every evidence entry → file, line, branch/commit (generated) |
| `PRESENTATION_REVISION_REPORT.md` | what changed and why, corrections, uncertainties |
| `PRESENTATION_VISUAL_QA.md` | two QA passes and the final render |
| `render/final/` | PNG of every slide; `render/contact_sheet_{main,backup}.png` |
| `assets/` | template copy; archived HLS reports of the vote core (with SHA-256) |
| `derived/` | vote metrics derived from recorded board outputs |
| `build/` | `build_v3.py`, `kit.py`, `notes_v3.py`, `make_docs.py`, `derive_vote_metrics.py`, `sheets.py`, `render.ps1`, `export_pdf.ps1` |

Rebuild from the repository root (needs `python-pptx`, Pillow; PowerPoint for rendering):

```bash
python docs/presentation_final_v3/build/build_v3.py     # .pptx + build/slide_meta.json
python docs/presentation_final_v3/build/make_docs.py    # evidence mapping + Persian script
powershell -File docs/presentation_final_v3/build/render.ps1 -deck <abs .pptx> -outdir <abs dir>
powershell -File docs/presentation_final_v3/build/export_pdf.ps1 -deck <abs .pptx> -pdf <abs .pdf>
python docs/presentation_final_v3/build/sheets.py <png dir> <prefix>
```

The first draft in `docs/presentation_final_v2/` is preserved unchanged.
