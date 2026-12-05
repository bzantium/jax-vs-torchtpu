# Round 12 skeptic verdicts

| row | real | sev | note |
|---|---|---|---|
| 1 | yes | high | step-device ~3 ms in every blocking trainer row; JAX step = device |
| 2 | yes | high | 12.38/10.16 = 1.22 (JAX excess on); 12.38/11.48 = 1.08 (both off) |
| 3 | yes | high | copy wait ~3.0 ms of 4.97; remaining 1.97 ≈ same-code 2.22; kernel cost ~ JAX default attention cost |
| 4 | yes | low | one run each; device order holds by 4.7% |
| 5 | yes | medium | fixed in run_attrib.sh before E30 ran |
| 6 | yes | low | drop 0.2.0 ms copy figures |
| 7 | no | - | post already says counts don't order the middle |
| 8 | yes | medium | compile out_in 0.192 vs in_out 0.238; #7277 unchecked under compile |
| 9 | yes | medium | 22 default / 24 heuristic off; idle 2.27 in-step + 1.16 between |
| 10 | yes | medium | trainer bf16 dots 111 -> 105, 6 tpu_custom_call |
| 11 | yes | low | strict block 7%, devbatch 12%; MLP short rows noisy in JAX too |
| 12 | yes | medium | cudnn module still in strict/fuse logs and the s1024 trainer dump |
| 15 | yes | low | README still 0.2.0 |
| 16 | yes | medium | defaults section ~20% of post |
| 17 | no | - | already removed |
| 18 | no | - | already closed |
