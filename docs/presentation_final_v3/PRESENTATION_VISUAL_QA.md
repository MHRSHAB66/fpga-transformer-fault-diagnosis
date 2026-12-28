# Visual QA Record

Rendering: Microsoft PowerPoint itself (COM export, 1600 × 900 PNG per slide, `build/render.ps1`), so the template's embedded Montserrat fonts render as they will at the presentation. The PDF was exported by PowerPoint (`build/export_pdf.ps1`).

| Pass | Directory | What was checked | Result |
|---|---|---|---|
| 1 | `render/pass1/` (55 slides, sheets `sheet_00…13.png`) | each slide individually: overflow, clipping, overlap, small text, empty space, misleading charts | 31 defects found (below) |
| 2 | `render/pass2/` | same checks after fixes, plus presentation-wide consistency | 3 remaining defects, fixed |
| final | `render/final/` (s01–s55), `render/contact_sheet_main.png`, `render/contact_sheet_backup.png` | full deck after the last fixes | no defects found by inspection |

## Pass 1 defects and fixes

| Slide | Defect | Fix |
|---|---|---|
| 2 | cards mostly empty, small text | body 14 pt, class chips added |
| 3 | tag column overlapped the slide references | tag column removed; references as pills |
| 4 | 1-character labels inside 0.08 in timeline segments | labels removed; one external label "copy + DMA 0.8 ms" |
| 4 | definition cards half empty | body 14 pt |
| 6 | chart headline overlapping the plot; stacked labels "4.2 4.0" colliding | chart moved down; labels shown only for the two large segments |
| 7, 10–13, 15 | orientation-strip labels wrapping out of their pills | labels shortened ("Aggregate", "FFN · LN", "Pool · Cls") |
| 9 | card text clipped at the bottom | card heights rebalanced, shorter heading |
| 12 | II diagram boxes overlapping into one block | redrawn as two staircases (II = 4: 16 cycles; II = 1: 7 cycles) |
| 13 | Gantt used only 60% of the width; latency label on the strip | scale widened to 8.1 in; labels moved |
| 14, 15 | titles breaking "N = 1024" and "20.48 ms" across lines | titles shortened |
| 14 | "2.05 M" wrapping inside a 0.9 in bar | value moved beside the bar |
| 18 | chevron labels broken letter by letter | replaced by rounded boxes with arrows |
| 18 | data labels with a trailing dot ("210.") | label format `General` |
| 20 | screenshot caption covered by the KPI row | screenshot reduced, KPIs moved down |
| 21, 24, 25 | miniature system diagrams unreadable (text overflowing every block) | replaced by a compact "PC role + PL contents" stack, same colours and orange outline |
| 22 | KPI value wrapping | value size 14 pt |
| 28 | data labels crossed by the deadline line; "73 misses" over the legend | labels inside bar ends in white; "73 late" inside the red bar |
| B9, B11, B13, B17, B19–B21, B23 | oversized note boxes, header wrapping ("misalignmen t"), two-line title | heights fitted, header abbreviated, title shortened |

## Pass 2 defects and fixes

| Slide | Defect | Fix |
|---|---|---|
| 4 | external label still wrapping | box widened |
| 28 | "73 late" placed on the deadline line | moved lower inside the bar |
| 29 | cards with empty lower half | body 12 pt |

## Presentation-wide checks (pass 2 and final)

- Titles: same box, position, font (Montserrat bold 20 pt) and centring on every slide; most main titles use two lines, by design (message titles).
- Margins: content between x = 0.5 and 9.5 in and y = 1.08 and 5.0 in. Source line at 5.04 in, 8 pt grey. Template footer and slide number unchanged.
- Typography: body 12–14 pt, labels 10–11 pt, sources 8 pt; smallest run in the file 8 pt (checked with python-pptx).
- Colours: one meaning per colour across all slides (see the revision report §6). Orange outline is used only for newly introduced blocks.
- Diagram continuity: the model strip (slides 7, 10–13, 15) and the PL stack (21, 24, 25) reuse one design with the active part highlighted.
- Charts: units on every value axis; HLS estimates, post-route values, board measurements, analytical and derived values carry their kind in the axis title, badge, caption or source line. Log scales are labelled. Percentage-point differences are written "pp".
- Rhythm: chart, diagram, table and card layouts alternate across the deck (contact sheet `render/contact_sheet_main.png`).
- Editability: all charts are native PowerPoint charts; all diagrams are shapes; the only raster images are the template logos and the real GUI screenshot.
- Speaker notes: all 55 slides carry Persian notes (right-to-left paragraphs).

## Known residual items

- Slide 20 contains a deliberate red placeholder for the board photograph.
- The 10 pt labels inside the compact PL stacks on slide 25 are the smallest in the main deck; they are readable on a projector, but the slide is meant to be read through its colours and outlines.
- LibreOffice was not used for QA; another renderer may substitute Montserrat if it ignores embedded fonts.
