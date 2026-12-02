# Round 15 (Phase 4 repo review, round 2) merged gaps

Lenses: reproduce, provenance, code (the lenses that found medium gaps in R14). Reviewed at 88ab60e/b3cdd10.

| id | lens | kind | sev | gap |
|---|---|---|---|---|
| R15-1 | code | code | medium | run_excess.sh repeats run_all.sh's devbatch run and a 0.2.0 "fixes" block into the same outputs |
| R15-2 | provenance | provenance | medium | "without tcmalloc the GPT rows moved 5% or less" covers only the plain-copy default rows the side pass ran |
| R15-3 | reproduce | provenance | low | matched-defaults, drift, tagged-dump and r14 rows ran ad hoc; script names and log names differ |
| R15-4 | code | code | low | analysis/op_breakdown.py orphan |
| R15-5 | code | code | low | plots.py crashes on a sweep without a 16,384-token traced row |
| R15-6 | code | code | low | ALT texts typed by hand |
| R15-7 | code | code | low | no pytest dev group |
| R15-8 | provenance | provenance | low | session list puts session-1 h2dnb rows in session 2 |
| R15-9 | provenance | provenance | low | launch-barrier: JAX's block also moves >2% |
| R15-10 | provenance | provenance | low | probe ms moved up to 12%, said "same numbers" |
| R15-11 | provenance | provenance | low | timeline path analysis/ vs results/; timeline JSON without _meta |
| R15-12 | provenance | provenance | low | four headline rows were single runs |
