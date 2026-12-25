# Physical Fold Test Checklist (cardstock, < $1)

Goal: get real, measured evidence for the paper's physical predictions. The model says that specimen A is harder
to close than specimen B. It also says that the diagonal creases of **both**
cells must stretch by several percent before they snap. Paper usually breaks at a few percent, so one or both cells
may crumple or tear first. That would be a real result about the limits of the model.
Until this is done, the paper must call this a *prediction*, not a result.

Record what actually happens, including if the prediction fails. A failed prediction,
honestly reported, is still a result.

## You need
- [ ] 200–300 gsm cardstock (A4/Letter), printer, ruler (mm), craft knife or scissors
- [ ] Empty ballpoint pen (for scoring), white glue or double-sided tape
- [ ] Phone camera (photos + one short video per test), two hardcover books
- [ ] Optional: a kitchen scale (to measure snap force), a friend to fold "blind"

## 1. Print
- [ ] Print pages 1 to 3 of `exports/cardstock_print_pack.pdf` at **100% scale** (turn off "fit to page").
      Do **not** open page 8: it says which specimen is which. Do not print the two Kresling `.svg` files
      for this test, because their file names give the answer away
- [ ] Measure the printed 50 mm scale bar. Write the measured value: ______ mm
      (redo the print if it is off by more than 1 mm)
- [ ] Note the cardstock weight and measured thickness (stack 10 sheets, measure, divide): ______ mm
- [ ] Optional: print pages 4 to 7 (Miura sheet and stent)

## 2. Build (do both Kresling cells the same way)
- [ ] Cut along the solid red lines
- [ ] Score dashed blue (mountain) creases on the printed face and dash-dot green (valley) creases on the back
- [ ] Pre-fold every crease to about 45°
- [ ] Roll into a tube and glue the grey tab inside the opposite seam; let it dry 15 min
- [ ] Label each cell A or B on the inside, as on the printed page
- [ ] Photo of both finished cells side by side, with a ruler in frame

## 3. Test each cell (3 times each)
For each trial: stand the cell between two books and press the top book down slowly. The top of the cell must be
free to turn. While you press, turn it about a quarter turn in the direction that pulls the diagonal creases tight,
then let go. (Pressing straight down is not enough: one of the cells is tallest at zero twist and has to turn through it.)
Stop if a panel starts to tear, and write that down.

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
| A | 1 | | | | | | | |
| A | 2 | | | | | | | |
| A | 3 | | | | | | | |
| B | 1 | | | | | | | |
| B | 2 | | | | | | | |
| B | 3 | | | | | | | |

Only now open page 8 of the print pack. It gives the key, the predicted heights in mm and the predicted
energy to close each cell. Say whether the heights agree within about 20% and whether A was harder to close than B.

## 5. Write it up
- [ ] Add a dated entry to `docs/lab_log.md` with the table, cardstock details, and photo/video file names
- [ ] Put 2–3 photos in `exports/figures/physical/`
- [ ] Update §7 of `docs/paper.md` / `docs/paper.tex`: replace "predicted outcome" with what you observed
- [ ] If the outcome was mixed, say so plainly and suggest why (panel stretch, cardstock thickness, glue seam stiffness, crease scoring, cutting errors)

## Caveats to keep in mind
- The two Kresling templates differ in crease assignment (8 mountains vs. 4 mountain / 4 valley) and in size,
  not only in how they were designed. Mention this when you report the comparison.
- One of the cells is almost untwisted when it is open. A cutting error of a few tenths of a millimetre can change
  the direction in which it wants to turn.
- The model assumes square ends that stay flat, vertical creases that never change length, and panels that can
  stretch but not tear.
