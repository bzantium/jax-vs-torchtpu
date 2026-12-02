# R16 verdicts

- R16-1 (medium): confirmed from the log dir (nb_seed1_h2dnb.log holds the DeferAndFuse run). Fixed.
- R16-8 (medium): confirmed against results/train.tsv: `torch.compile bf16 11 h2dnb` loss_last100
  1.5022, JAX order 11 1.4021, trainer order 11 1.3951, fuse order 11 1.3816. Fixed in text; not
  rerun (one run per order; the post says it can't tell noise from a difference).
- Lows: applied as listed. R16 is the third repo round; the loop stops here.
