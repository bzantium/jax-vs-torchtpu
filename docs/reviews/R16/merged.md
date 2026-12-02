# R16 (repo round 3 of 3): merged gaps

Lenses: code, reproduce, readme, provenance.

| id | lens | severity | gap | fix |
|---|---|---|---|---|
| R16-1 | code | medium | `nb_<tag>.log` named by tag only, so modes overwrote each other's logs | log names carry the mode (2b1d763); lost logs listed in results/README.md |
| R16-2 | reproduce | low | seed-11 trainer flag row ran by hand, not in a script | added to run_flashflag.sh (2b1d763) |
| R16-3 | code | low | a partial run dropped env.tsv rows of stages it skipped | env() merges old rows (2b1d763) |
| R16-4 | readme | low | README intro said "same math" without the attention/GELU caveat | qualified (ef65514) |
| R16-5 | readme | low | known_issues layout item from 0.2.0 rows; 0.3.0 note scope unclear | rewritten from 0.3.0 rows, scope stated (ef65514) |
| R16-6 | readme | low | notes.md 0.2.0 sections not marked | marked (ef65514) |
| R16-7 | reproduce | low | figures.sh skipped diagrams, animations, cover | runs all (ef65514) |
| R16-8 | provenance | medium | loss band sentence checked only batch order 1; torch.compile order 11 ends at 1.50 | results.md and post compare per order |
| R16-9 | provenance | low | MLP ranking holds only for the queued column | already says "queued (`ms_pipe`)" with the 1,024-token per-call exception |
| R16-10 | provenance | low | excess-precision "don't change" is device time only | says "on the device", names strict eager's queued move |
| R16-11 | provenance | low | ptmalloc probe_detect JSONs lack `_meta` | listed under known gaps in results/README.md |
