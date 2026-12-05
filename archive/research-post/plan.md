# Experiment plan

Threads: T1 eager dispatch and constants, T2 DeferAndFuse splits, T3 torch.compile breaks and
copies, T4 the one-program comparison and its defaults (attention, excess precision, GELU),
T5 throughput across sizes, T6 numerics. Retroactive for E1-E16 (they ran before the skill).

| id | question (hypothesis) | serves | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---:|---:|---|
| E1 | H2, constant folding | eager modes; jax.jit (tracing) | T1 | 128 elementwise ops, small/large, runtime and Python scalars | ms, programs, device ms | 3 | 0.2 | done (E1) |
| E2 | matmul throughput | strict eager -O1 paragraph | T5 | bf16 matmul sizes | TFLOP/s | 3 | 0.3 | done (E2) |
| E3 | fp32 precision defaults | "one default the two share" | T4 | 4096 fp32 matmul per precision | ms, rel. error | 3 | 0.1 | done (E3) |
| E4 | H3 fusion | eager modes; jax.jit; DeferAndFuse; GELU and layout | T1 | MLP forward 2048 tokens | programs, device ms | 3 | 0.1 | done (E4) |
| E5 | recompiles | jax.jit (compile per shape) | T1 | 24 sequence lengths | first/cached pass | 1 | 0.2 | done (E5) |
| E6 | H3, H4 | DeferAndFuse launch; timeline figure | T2 | transformer block train step | ms, programs, timeline | 3 | 0.2 | done (E6) |
| E7 | host reads | (not in the post) | T2 | a read every step | ms | 3 | 0.1 | done (E7); results.md only |
| E8 | H4 | DeferAndFuse probe table and rule | T2 | probe cases | programs per call | 1 | 0.2 | done (fuse probes) |
| E9 | H3 at sizes | SingleTraceTrainer (sweep figure) | T5 | MLP train/fwd sweep 256-65,536 tokens | latency, TFLOP/s, memory | 3 | 1.0 | done (MLP sweep) |
| E10 | H5 | Where it ended up (GPT table, losses) | T4 | char GPT bf16, 1,000 steps, all modes, 2-3 batch orders | ms/step, MFU, loss | 2-3 | 2.0 | done (GPT) |
| E11 | H1 | The setup (parity) | T6 | fp32 parity, AdamW parity | loss, grad error | 1 | 0.1 | done (parity) |
| E12 | defaults | excess precision paragraph | T4 | allow_excess_precision flipped both sides | device ms | 1 | 0.3 | done (excess) |
| E13 | H5 | attention precision table | T4 | attention precision matched both ways | ms/step | 2 | 0.5 | done (GPT, matched) |
| E14 | splash on both sides | SingleTraceTrainer (splash not traceable) | T4 | Pallas splash in GPT and block | ms | 1 | 0.3 | done (splash) |
| E15 | layout cause | GELU and layout paragraph and table | T4 | (out,in)/(in,out) both sides, ReLU, exp-GELU in JAX, HLO dumps | device ms | 1 | 0.2 | done (E4) |
| E16 | checks | torch.compile breaks and copies; setup (launch barrier) | T3 | graph breaks, launch barrier, SDPA copies | logs, ms, HLO | 1 | 0.3 | done (Checks) |
| E17 | H5 on the GPT: is the remaining gap the GELU? | attention/defaults table, TL;DR | T4 | GPT bf16 scores, ReLU both sides; JAX exp/divide GELU | ms/step, loss | 2 | 0.2 | done; gelusig diverged |
| E18 | H5: excess precision matched on the GPT | attention/defaults table | T4 | trainer and compile excess on (cold), JAX off | ms/step | 1 | 0.1 | done |
| E19 | device-resident batches in the trainer | SingleTraceTrainer caveat | T4 | DEVICE_BATCHES=index | ms/step, device ms | 1 | 0.05 | done; cause parked |
| E20 | H5 at another size: does the one-program ranking and the 10% bound hold? | defaults table bound; guidance | T4 | GPT seq 1024, d 768, batch 16, 300 steps: JAX default, bf16, trainer SDPA, written-out, ReLU pair | ms/step | 1 | 0.3 | done (A larger GPT); + JAX splash |
| E21 | is the MLP sweep's one-program gap the GELU? | "At large sizes the compiler decides" | T5 | MLP train 16,384 and 65,536 tokens, ReLU, JAX jit and trainer | ms, ms_pipe | 1 | 0.1 | done (MLP sweep train) |
| E22 | does compiled autograd bring torch.compile's step to fewer programs? | torch.compile section (breaks) | T3 | block and GPT with COMPILED_AUTOGRAD=1 | programs, ms | 1 | 0.1 | done (Checks): no change |

## Update: TorchTPU 0.3.0 (round 10 on)

Thread T7 is the version update. Revised after the round 10 plan review (docs/ledger.md P10-*)
and after Gate A (2026-12-02): every run uses the latest PyPI stack, installed exactly on the
Colab v5e-1 image (not its preinstalled packages):

```bash
pip install "jax[tpu]==0.12.1" "jaxlib==0.12.1"             # pulls libtpu 0.0.53.*
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps torch-tpu==0.3.0
pip install optax==<the image's version>                    # recorded in env.tsv
pip list | grep -Ei "^(jax|jaxlib|libtpu|torch|torch.tpu|optax) "
```

Run tag: `v5e-torchtpu030-<date>` (E25, E26, C2); the 2026-12-01 tag stays as it is. Order on
one runtime: E23, E25, E26, C2. C2's 0.2.0 positive control runs only for a finding that does not
reproduce on 0.3.0 (to tell "fixed" from "the check is broken"); no other 0.2.0 runs.

| id | question (hypothesis) | serves | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---:|---:|---|
| C1 | (code) every result records its package versions and host | traceability; drift (P10-1) | T7 | `_meta` gets torch, torch_tpu, jax, jaxlib, libtpu, optax versions (importlib.metadata) and CPU model and core count; env.tsv shows them | | | 0 | done (fd42731) |
| C2 | (code + run) U4 checks | U4 sentences (map in brief); docs/known_issues.md | T7 | `scripts/run_issue_checks.sh TAG`: (1) #7280 on the torch.compile chain bench: cold with the flag off, cold with it on (positive control, about 2x expected), then on with the cold-off run's cache warm (`TORCHINDUCTOR_CACHE_DIR` shared, `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, `TORCHINDUCTOR_AUTOGRAD_CACHE=1`); (2) GELU form in the MLP forward HLO (exp/divide or tanh); (3) splash inside SingleTraceTrainer (exit status and error); (4) the op tied to SDPA under torch.compile and its copies (analysis/hlo_copies.py on the checks dump); (5) `torch.tpu.optimizers.Sgd` in the trainer; (6) the trainer's exit code. Runs on 0.3.0; 0.2.0 positive control only for a finding that does not reproduce | pass/fail per finding, ms, error text | 1 | 0.15 | done (2d82ea9; results/issue_checks.tsv) |
| C3 | (code) version table | the setup's 0.2.0-to-0.3.0 table or sentence | T7 | `analysis/compare_versions.py`: TorchTPU rows of the 0.3.0 and 0.2.0-control tags side by side with % change and the moved rule from the brief; JAX rows of the new tag against 2026-12-01 as a drift column; results/versions.tsv and an AUTO:versions block | ms, programs, % | | 0 | dropped (user 2026-12-02: no 0.2.0-vs-0.3.0 comparison in the post) |
| C4 | (code) Reproduce pins versions | README Reproduce; post "Try it yourself" if any | T7 | README and docs/guide.md get the install lines above and the new tag; the follow-up loop matches the trimmed stages; docs/results.md setup line; known_issues version line | | | 0 | done (README, guide; post pending) |
| C5 | (code) U7 mechanism | the attention part's "18 matrix multiplications with fp32 output" sentence | T7 | `analysis/hlo_dtypes.py`: in the new gpt_jax and gpt_trainer dumps, dot/convolution ops by output dtype and the dtype of the tensors tied to SDPA | counts | | 0 | done (hlo_dtypes.py; 18 vs 0 on both tags) |
| C6 | (code) trim the stages | P10-16, P10-17 | T7 | trainer ATTN=manual GPT line moved into run_all's train stage; the follow-up loop drops fixes, excess (run_all calls it), splash's TorchTPU runs, investigate sections 3, 5 and 7 (except the JAX splash GPT run), gpt_defaults' gelusig and DEVICE_BATCHES=index runs; E7 left in bench "all" (seconds) | | | 0 | done (fd42731) |
| E23 | environment for every U | setup paragraph | T7 | fresh Colab V5E1: `pip list`, `lscpu`, `nproc`; install per above; a trivial matmul on the TPU | versions, ok | 1 | 0.1 | done (journal round 11) |
| E25 | U1, U2, U5, U6, U8 | every section's numbers; GPT table; MLP sweep figures; DeferAndFuse table; parity paragraph | T7 | `scripts/run_all.sh v5e-torchtpu030-<date>` on 0.3.0 (benches, probes, dumps, MLP sweep, GPT all modes incl. trainer written-out, parity, excess) | as in the 0.2.0 run | as in run_all | 0.7 | done (v5e-torchtpu030-2026-12-02) |
| E26 | U3, U7, U8 | defaults section (attention table, excess precision, GELU table), seq-1024 table, torch.compile section | T7 | trimmed follow-ups on the same tag: investigate (1, 2, 6 and the JAX splash GPT), attn_precision, layout, checks, gpt_defaults, scale (plus a trainer seq-1024 HLO dump, E27), compiled_autograd | as in the 0.2.0 run | as in each script | 0.45 | done (same tag) |
| E27 | U3 mechanism: which kernel the trainer's SDPA runs at seq 1024 | one clause in the seq-1024 paragraph | T7 | trainer GPT seq 1024, 8 steps, `TORCH_TPU_INTERNAL_XLA_OPTIONS=xla_dump_to=...`, on 0.3.0 (in E26); custom-call targets and ops tied to SDPA | targets, op counts | 1 | 0.05 | done (dumps_scale; 6 tpu_custom_call) |
| E28 | does preloading tcmalloc (torch_tpu 0.3.0's import warning) move host-bound rows? | one sentence in the setup if host-bound rows move a lot (user, 2026-12-02) | T7 | the first pass without preload, retagged `v5e-torchtpu030-ptmalloc-2026-12-02` (bench, probe, mlp, train stages) against the main tag (every process preloads `libtcmalloc_minimal.so.4`) | ms per row | 1 | 0.53 | done (side run) |
| E29 | why the GPT loop's host now waits on every TorchTPU step (dispatch about equal to the step; with batches on the device it doesn't) | the trainer section and the defaults table: is the trainer's 0.3.0 gap a host copy that user code can avoid? | T7 | `scripts/run_h2d.sh`: trainer and strict eager with the batch copy `non_blocking=True`, and from pinned memory | ms/step, dispatch ms, device ms | 1 | 0.05 | done (trainer 14.66 ms with non_blocking copy) |
| E30 | which package moved the trainer rows: torch 2.15 or the rest of the stack (torch_tpu 0.3.0, libtpu 0.0.53, JAX 0.12.1)? | one or two sentences in the setup and the trainer section (user, 2026-12-02) | T7 | `TORCH_VERSION=2.14.1 bash scripts/install_tpu.sh`, then `scripts/run_attrib.sh v5e-torchtpu030-torch2141-<date>`: trainer GPT default (2 batch orders), non_blocking copy, written-out attention, fp32 scores, ReLU, the trainer HLO dump, seq 1024 SDPA; then torch 2.15.0 reinstalled and the trainer default rerun once on the same runtime as a reference | ms/step, device ms, custom calls, copies | 1-2 | 0.6 | dropped (user, 2026-12-02: attribute by reading code instead, E31) |
| E31 | what in torch_tpu 0.2.0..0.3.0 makes the batch copy block and the trainer's SDPA run a custom kernel? | the cause sentences in the trainer section, with links (user, 2026-12-02) | T7 | read `release/0.2.0`..`release/0.3.0` of google-pytorch/torch_tpu (copy path, SDPA dispatch in SingleTraceTrainer, SHLO softmax form), torch 2.14 to 2.15 only where torch_tpu calls into it; write `docs/notes.md` | file:line and commit links | - | 0 | done |
| E32 | does turning off libtpu's softmax rewrite remove the trainer's custom calls and copies, and how much device time does it give back? | confirms or refutes the E31 cause by measurement | T7 | `scripts/run_flashflag.sh` (LIBTPU_INIT_ARGS=--xla_tpu_enable_flash_attention=false): trainer default, trainer non_blocking, JAX default, trainer dump, seq-1024 trainer non_blocking | ms/step, device ms, custom calls, copies | 1 | 0.1 | done |
| E33 | round 12 fixes: every quoted TorchTPU GPT row with the non_blocking copy; same-code trainer with excess precision on; two more orders at seq 1024; torch.compile GELU dump in both layouts | E12-1, E12-2, E12-4, E12-8 | T7 | `scripts/run_nonblocking.sh`, `scripts/run_gelu_dump.sh` | ms/step, device ms, tanh/exp/divide counts | 1-3 | 0.3 | done |
| E34 | same-code gap with GELU and softmax precision matched (draft review D13-24, D13-25) | what is left at one program | T6 | `scripts/run_samecode.sh`: trainer ATTN=manual ACT=relu, ATTN=manualbf16, dumps | ms/step, device ms, f32 ops on the scores | 1-2 | 0.1 | done |
| E24 | 0.2.0 control on the same runtime, one pass after E25/E26 | the version table only | T7 | `scripts/run_control.sh v5e-torchtpu020-<date>` on 0.2.0: GPT 1,000 steps seed 1 in strict, fuse, compile (SDPA and written out), trainer (SDPA and written out); block bench strict, fuse, compile (SDPA and written out); MLP train at 256, 16,384 and 65,536 tokens in the four TorchTPU modes; seq-1024 trainer SDPA and written out; the E27 dump; C2's 0.2.0 part runs in this pass but is counted in C2 | ms, programs, device ms | 1 | 0.35 | dropped (user 2026-12-02: no 0.2.0-vs-0.3.0 comparison in the post) |

Total about 1.45 h of TPU after dropping E24, installs included; planned 3 h, hard ceiling 6 h
on Colab v5e-1 (Gate A, 2026-12-02).
