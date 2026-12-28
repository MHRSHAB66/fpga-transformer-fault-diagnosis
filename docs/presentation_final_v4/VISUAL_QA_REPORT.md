# Visual and Readiness QA Report (v4)

## Rendering

The deck was rendered by Microsoft PowerPoint itself (COM export, 1600 × 900 PNG per slide, `build/render.ps1`). The template's embedded Montserrat fonts therefore render as they will at the defense. The PDF was also exported by PowerPoint (`build/export_pdf.ps1`). Review sheets were made with `build/sheets.py`.

| Pass | Directory | Scope | Result |
|---|---|---|---|
| 1 — technical | `render/pass1/` (s01–s55 + sheets) | claims and numbers on every changed slide against code, reports and the evidence mapping; first visual look | layout defects on 7 slides (table A); 1 technical defect on B2 (table B) |
| 2 — visual | `render/pass2/` | every slide individually: overflow, clipping, overlap, wrapping, empty space, label placement, then deck-wide consistency | the 7 layout defects confirmed fixed; no new layout defect |
| 3 — readiness | `render/final/` (s01–s55), `render/contact_sheet_main.png`, `render/contact_sheet_backup.png`, PDF | final file after the B2 fix: package validation, fonts, notes, timing, evidence mapping, residual items | no blocking defect; residual items listed below |

Which renders changed between passes (pixel comparison of the PNGs):

- **pass1 → pass2:** slides 7, 8, 9, 13, 28, 29 and 30. Slide 1 also differs, but only by anti-aliasing noise; the crops are visually identical.
- **pass2 → final:** slide 32 (B2) only.
- **All other slides:** pixel-identical across all three passes.

## A. Layout defects found in pass 1 and fixed

| Slide | Defect | Fix |
|---|---|---|
| 7 | subtitle and source line wrapped to a second line | shortened |
| 8 | first worked-example line wrapped | line shortened |
| 9 | lower half of the "What was tested" card empty | card text and height rebalanced |
| 13 | empty space in the cards beside the Gantt view | card heights fitted |
| 28 | "73 late" label overflowed its bar; chart crowded by the new assumptions band | label resized; chart shortened to make room for the band |
| 29 | card with an empty lower half | card fitted to its new boundary text |
| 30 | merged table almost touching the research strip below | row height 0.46 in; left-aligned cells |

## B. Technical defect found in QA and fixed

| Slide | Defect | Fix |
|---|---|---|
| B2 (32) | linear row showed the bias added after requantization, which contradicts slide 8 and the code | `y = clamp(round((Σ q_x q_w + q_b) · M)), q_b = round(b / (s_x s_w)), M = s_x s_w / s_y` |

## Deck-wide checks (passes 2 and 3)

- **Package:** the `.pptx` passes the pptx skill's `validate.py` ("All validations PASSED"); 55 slides; 11 native charts; diagrams are shapes. The only raster images are the template logos and the real GUI screenshot.
- **Titles:**
  - same box, position, font and centring on every slide;
  - new or changed titles on slides 7, 8, 9, 13, 29 and 30 render within the title box (slides 8 and 13 use two lines, like the other message titles).
- **Margins:** content between x = 0.5 and 9.5 in. The source line is at y = 5.04 in, 8 pt grey; the template footer and slide number are unchanged.
- **Font sizes (python-pptx, text runs above the source line):**

  | Location | Smallest run |
  |---|---|
  | Main slides | 10 pt on 15 slides, 11 pt on 7, 12 pt on 6 |
  | Backups | 11–12 pt |
  | Exceptions | slide 12, 8 pt: "it 0–3" iteration labels inside the 0.2 in II-staircase boxes; slide 20, 9 pt: the photo placeholder |

- **V1–V4 continuity:** slides 21, 24 and 25 use the same compact PC + PL stack, with an orange outline only on the block each version adds. The model strip on slides 7 and 10–13 highlights the active part in the same style.
- **Evidence beside claims:** every main slide carries a source line. HLS estimate, post-route, board, analytical and derived values are labelled by kind in the axis titles, badges, captions or source lines. Slide 28 shows the assumptions band; slide 29 shows the measurement boundary.
- **Real-time wording:** slide 28's title is "No Deadline Misses Were Observed at the Board Boundary Under Controlled Scheduling", and its band lists the conditions. Slide 29 says "soft real time" for the PC path. Slide 30, Q5: "board: no misses observed (V3 100 k, V4 30 k, hashes recorded)" / "no formal WCET". The phrase "hard real time" does not appear on any slide.
- **Speaker notes:** 55/55 slides carry Persian notes in the fixed structure (time, main message, pointing cues, essential, optional, transition, defense).
- **Backups:** the contact sheet shows B1–B25 with consistent table styling. B24 and B25 match the existing backup layout.
- **Cross-references:** all are by B-label; no reference to absolute slide numbers above 30 (grep over the builder and notes).

## Known residual items

- **Slide 20:** a deliberate red "PLACEHOLDER — ASSET NEEDED" box for the board photograph. **Replace it before the defense.**
- **Slide 12:** the 8 pt iteration labels are readable on screen and decorative on a projector; the staircase shape carries the message (II 4 vs II 1).
- **Slide 25:** the 10 pt labels in the four compact PL stacks are the smallest body text that carries meaning. The slide is read through its colours and outlines.
- **B2:** the linear row wraps onto two lines inside its cell (readable; backup only).
- **Not checked:** LibreOffice rendering, a projector test, and Presenter View display of the RTL notes.
