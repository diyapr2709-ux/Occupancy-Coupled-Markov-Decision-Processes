# Exploratory planner maps on a data-grounded instance (v2), dev tier

Fixed 2026-11-29, about 16:15, before any map on this instance exists. Exploratory: these maps make no claim, test
nothing preregistered, and touch no setting of Claim A's tests (class sizes (2, 2)) or Claim B's (8, 5, 4, 2, 1).
They describe the planner landscape of an instance family the next round may preregister.

- **Instance:** class sizes (5, 4, 3, 3, 3, 2, 2, 1, 1), 24 drugs in 9 mechanism classes, taken from the 24-drug
  E. coli cross-resistance panel in references/2026-11-29-ocmdp-v2-data.md (its Table 1 grouping). Only the class
  structure is taken; the environment's own block cross-resistance stands in for the measured matrix, which no code
  reads yet.
- **Delay:** 1 quarter (the use-to-resistance lag of about 2-4 months in the promoted lag review). Also 0 and 2, to
  bracket it.
- **Memory lam:** 0.5 and 0.8. No promoted source measures it; 0.8 halves an occupancy's weight in about three
  quarters.
- **kappa x delta:** {0.1, 0.2, 0.4} x {0.025, 0.05, 0.1}, nine settings, swept because no promoted source measures
  either on a quarterly scale.
- **Noise sigma:** {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, the grid of the Claim A maps.
- **Horizon 40, 40 episodes, dev tier**, the policies and contrasts of experiments/sweep_phase_diagram.py unchanged,
  from a clean commit. One report per (kappa, delta) setting, each whole on one platform.
- **Use:** descriptive maps of the planned-once minus greedy contrast and its crossings on a realistic class
  structure, for choosing the next round's instance family before its preregistration. Nothing read from them is
  quoted as a result.
