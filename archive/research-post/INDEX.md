# Archive: research-post state

What the research loop behind the post kept, moved here when the repo was trimmed after the post
was final. Nothing here is needed to rerun the post; it is what an update of the post starts from.
Later state changes (Published, Announced) go to `brief.md`.

| Path | What it is | Why kept |
|---|---|---|
| `brief.md` | reader, promise, scope, Gate A decisions, the TorchTPU 0.3.0 update section | the decisions an update must keep |
| `plan.md` | experiments E1-E34 and checks, with their status | which experiment produced which result |
| `ledger.md` | every review gap and the commit that closed it | what was checked |
| `journal.md` | session log: runs, compute spent, verify results | run history (two Colab sessions for the 0.3.0 tag) |
| `gate_a.md` | the Gate A summary for the 0.3.0 update | what the user approved |
| `reviews/R10`, `R12`-`R16` | merged findings and skeptic verdicts per round, with the lens prompts | the review records |
| `probe/` | `probe_torchtpu_diff.sh` and its output (`torchtpu030/`: upstream changelog, wheel diff, 0.2.0 SDPA lowering) | the starting point for the next TorchTPU version; the script reads the 0.2.0 run, now in git history, and writes to `results/probe/` |
| `trim.md` | the keep, archive and delete table of the post-final trim | the decisions behind the current layout |
| `commit-map-2026-12-05.txt` | old to new commit SHAs from the 2026-12-05 history rewrite (personal emails removed) | resolves `_meta.git_sha` in raw results and SHAs in older notes |
