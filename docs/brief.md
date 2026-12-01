# Brief

Written after the fact: this run started before the research-post skill existed. The decisions
below were made with the user during the session (2026-12-01) and are recorded here so the
review workflow and a resumed session can read them.

- **Topic:** What JAX and TorchTPU turn one training step into on a TPU, and why the speed differs
  when the math is the same.
- **Environment:** Colab TPU v5e-1 runtime (Colab MCP), JAX 0.11.2, torch 2.14.1, torch_tpu 0.2.0,
  libtpu 0.0.50. GCP credits are exhausted: Colab only.
- **Reader:** An ML engineer who writes PyTorch (probably on GPUs) and is deciding whether and how
  to run on TPU. Has heard of JAX and XLA, has not looked at what a TPU actually runs per training
  step.
- **Promise:** On a TPU, speed is decided by how many XLA programs one training step becomes and
  what goes into each. JAX and TorchTPU compute the same math, but only `jax.jit(train_step)` and
  TorchTPU's `SingleTraceTrainer` turn a step into one program; with one program on both sides,
  what remains are defaults (attention precision, excess precision, how GELU is lowered).
- **Main question:** Both frameworks hand XLA the same model on the same chip. Why is one training
  step 1 program in JAX and 438 in TorchTPU's default mode, and why don't the fusing modes get to 1?
- **Narrative style:** 4. Comparison (+ explainer for "what a TPU runs"), because the material is
  the same task done several ways on one machine, and the reader's decision is which way to use.
- **Hypotheses:**
  - H1: The arithmetic matches (parity at fp32/highest), so speed differences are not numerics.
  - H2: Per-operator dispatch costs about the same in both frameworks' eager modes.
  - H3: Programs per step predicts the ranking of modes on a train step.
  - H4: DeferAndFuse cuts a train step at deferred tensors shared by several results.
  - H5: With one program per step on both sides, JAX and TorchTPU are within ~10%; the rest is
    defaults, not the compiler. (Round 5: holds; with attention and activation matched the
    trainer is 4% ahead.)
- **Structure:**

  | part | section | job | words |
  |---|---|---|---:|
  | hook | intro, TL;DR | the expectation and the gap | 300 |
  | model | What a TPU runs | launch cost and lost fusion, one diagram | 350 |
  | setup | The setup | modes table, workloads, parity | 400 |
  | compare | eager, jax.jit, DeferAndFuse, torch.compile, SingleTraceTrainer | how each splits a step, one experiment each | 1,500 |
  | defaults | Where they really differ | attention precision, excess precision, GELU and layout, fp32 default | 600 |
  | ending | Where it ended up, Try it yourself | GPT table, lessons, guidance, what's left | 500 |

- **One post or a series:** one post.
- **Title candidates:** "Same Math, Different Programs: JAX and TorchTPU on a TPU" (approved).
- **Cover idea:** one program against many. Candidates A (four cards with program blocks), C
  (shatter), D (graph cut), E (1 vs 438). The user chose A.
- **Out of scope:** Colab logistics and costs, the review rounds, dead ends and trial and error
  (user decision), a program/sprint line (user decision), v6e and multi-chip.
- **Companion repo:** bzantium/jax-vs-torchtpu (private until the user says otherwise).

## Gate A

- **Approved:** 2026-12-01, in conversation: repo private, review with Claude then the user,
  title as above, no dead ends, no program line, attention-precision story included, bf16
  comparisons, follow-up checks 1-5.
- **Compute cap:** Colab TPU v5e-1 only. No hour cap was set explicitly; the runs so far used
  about 6 h. Further runs stay small (under 2 h) without asking.
- **Gate B (2026-12-02):** cover isometric chosen; the full fresh-clone run of "Try it yourself"
  (about 2 h, over the remaining cap) approved by the user.
