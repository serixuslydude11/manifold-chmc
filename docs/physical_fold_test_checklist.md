# Physical Fold Test Checklist (cardstock, < $1)

Goal: get real, measured evidence for the paper's one physical prediction:
the **zero-thickness** Kresling design jams or buckles when folded from real sheet,
while the **finite-thickness (IPC)** design snaps cleanly between its two stable states.
Until this is done, the paper must call this a *prediction*, not a result.

Record what actually happens, including if the prediction fails. A failed prediction,
honestly reported, is still a result.

## You need
- [ ] 200–300 gsm cardstock (A4/Letter), printer, ruler (mm), craft knife or scissors
- [ ] Empty ballpoint pen (for scoring), white glue or double-sided tape
- [ ] Phone camera (photos + one short video per test), two hardcover books
- [ ] Optional: a kitchen scale (to measure snap force), a friend to fold "blind"

## 1. Print
- [ ] Print `exports/kresling_zero_thickness.svg` and `exports/kresling_finite_thickness.svg`
      at **100% scale** (turn off "fit to page")
- [ ] Measure the printed 50 mm scale bar. Write the measured value: ______ mm
      (redo the print if it is off by more than 1 mm)
- [ ] Note the cardstock weight and measured thickness (stack 10 sheets, measure, divide): ______ mm
- [ ] Optional: print `exports/stent_ift_finite.svg` and `exports/miura_ori_2x2.svg`

## 2. Build (do both Kresling cells the same way)
- [ ] Cut along the solid red lines
- [ ] Score dashed blue (mountain) creases on the printed face and dash-dot green (valley) creases on the back
- [ ] Pre-fold every crease to about 45°
- [ ] Roll into a tube and glue the grey tab inside the opposite seam; let it dry 15 min
- [ ] Label each cell on the inside with a code (A / B) so a second person can test them blind
- [ ] Photo of both finished cells side by side, with a ruler in frame

## 3. Test each cell (3 times each)
For each trial: stand the cell between two books, press the top book straight down slowly, then release.

- [ ] Measure deployed height before pressing (h_dep)
- [ ] Measure height in the collapsed state, if it reaches one (h_col)
- [ ] Does it **latch** (stay collapsed by itself after you let go)? yes / no
- [ ] Does it **snap back** to deployed when pulled gently? yes / no
- [ ] Do panels **collide, buckle, crumple or tear** before latching? Describe where
- [ ] Optional: weight on the top book at the moment it snaps (kitchen scale under the cell): ______ g
- [ ] Video of at least one trial per cell

## 4. Results table (copy into the lab log)

| Cell | Trial | h_dep (mm) | h_col (mm) | Latches? | Snaps back? | Jams / buckles / tears? | Snap load (g) | Notes |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- | ---: | :--- |
| zero-thickness | 1 | | | | | | | |
| zero-thickness | 2 | | | | | | | |
| zero-thickness | 3 | | | | | | | |
| finite-thickness | 1 | | | | | | | |
| finite-thickness | 2 | | | | | | | |
| finite-thickness | 3 | | | | | | | |

Compare with the simulation: the finite-thickness cell's predicted stroke is 0.499 (model units).
Convert using the printed scale and say whether it agrees within about 20%.

## 5. Write it up
- [ ] Add a dated entry to `docs/lab_log.md` with the table, cardstock details, and photo/video file names
- [ ] Put 2–3 photos in `exports/figures/physical/`
- [ ] Update §7 of `docs/paper.md` / `docs/paper.tex`: replace "predicted outcome" with what you observed
- [ ] If the outcome was mixed, say so plainly and suggest why (cardstock thickness vs. model `d_hat`, glue seam stiffness, crease scoring)

## Caveat to keep in mind
The two Kresling templates differ in crease assignment (8 mountains vs. 4 mountain / 4 valley),
not only in modelled thickness. Mention this when you report the comparison.
