# Gate A: JAX vs TorchTPU 글, TorchTPU 0.3.0 업데이트

## 요약

"Same Math, Different Programs" 글(TorchTPU 0.2.0 기준)이 0.3.0에서도 맞는지 확인하는 업데이트입니다.
아직 LinkedIn에 소개하지 않은 글이라, brief에 **Announced: not yet**으로 기록했습니다. 그래서 "Update" 섹션을
따로 달지 않고 본문을 그 자리에서 고칩니다. 0.3.0 숫자가 본문의 기준이 되고, URL과 slug는 그대로입니다.

지금까지는 CPU에서만 조사했습니다(TPU 0 h). 결론부터 말하면, 글의 주장이 0.3.0에서 깨진다는 근거는
아직 없습니다. 다만 숫자 전체가 바뀌었을 수 있습니다. 두 가지 이유가 있습니다.

- 번들된 XLA 커밋이 바뀌었습니다(82e6c31 -> ce10752). 모든 lowering과 컴파일 결과가 움직일 수 있다는 뜻입니다.
- attention 쪽 변경이 seq 1024 표(trainer SDPA 62.1 ms 대 JAX splash 46.7 ms)를 바꿀 가능성이 가장 큽니다.
  FlashAttention이 Kiln으로 옮겨졌고, Flash/Splash tiling heuristic이 바뀌었고, 짧은 sequence는 XLA SDPA로
  라우팅됩니다.

그래서 0.3.0으로 전체 파이프라인을 다시 돌리고, 같은 런타임에서 0.2.0 대조군을 한 번 돌리는 계획을 제안합니다.
TPU 사용량은 약 1.8 h이고, cap은 3 h로 제안합니다.

## 주제와 약속 (기존 약속 유지, 결과가 반박하면 다시 묻겠습니다)

- **질문:** JAX 0.11.2, torch 2.14.1, libtpu 0.0.50, 같은 v5e-1 칩을 그대로 두고 torch_tpu만 0.2.0에서 0.3.0으로
  바꾸면, 글의 어떤 주장과 숫자가 그대로이고 어떤 것이 바뀌는가?
- **약속:** TPU에서 속도는 한 step이 XLA program 몇 개로 쪼개지는지, 그리고 각 program에 무엇이 들어가는지로
  정해집니다. `jax.jit(train_step)`과 `SingleTraceTrainer`만 step당 program 하나를 만듭니다. 양쪽 모두
  program이 하나일 때 남는 차이는 기본값과 attention kernel입니다.
- **독자:** GPU에서 PyTorch를 쓰다가 TPU를 검토하는 ML 엔지니어입니다(기존과 같음).
- **서사 스타일:** 4. Comparison(+ explainer)으로 유지합니다. 같은 일을 같은 기계에서 여러 방식으로 비교하는
  구조가 그대로이기 때문입니다.
- **제목 후보:** (1) 현재 제목 "Same Math, Different Programs: JAX and TorchTPU on a TPU"를 유지(추천, 버전이
  제목에 없음) (2) "... JAX and TorchTPU 0.3.0 on a TPU"

## 글 구조 (기존 표 유지, 바뀌는 곳만)

| part | section | job | 업데이트에서 바뀌는 것 |
|---|---|---|---|
| hook | intro, TL;DR | 기대와 격차 | TL;DR 헤더를 0.3.0으로, 숫자 교체. U3/U7/U8이 깨지면 첫 bullet과 마지막 bullet을 다시 씀 |
| model | What a TPU runs | launch cost와 lost fusion | 없음 |
| setup | The setup | 모드 표, workload, parity | 버전 줄 옆에 0.2.0 -> 0.3.0 비교 표 추가(움직인 TorchTPU 행만, 없으면 한 문장). "torch 2.14.1 고정, 2.15는 측정 안 함" 한 구절 |
| compare | eager, jax.jit, DeferAndFuse, torch.compile, SingleTraceTrainer | 모드별 program 분할 | 숫자 교체. program 수가 바뀌면 subtitle, cover, image_alt, timeline까지 수정 |
| defaults | Where they really differ | attention 정밀도, excess precision, GELU | 숫자 교체. seq 1024 표와 kernel 한 구절. GELU 문단에 "0.3.0의 erfc 수정은 exact GELU 대상이고 tanh 형태는 그대로" 구절(C2가 확인하면) |
| ending | Side by side, and what to take away (안의 "What's left" 문단 포함) | GPT 표, 교훈, guidance | 숫자 교체. upstream issue 상태 갱신 |

가설별로 어느 문장이 바뀌는지는 brief의 "Which post sentences each hypothesis backs"에 정리해 두었습니다.

## 가설 (각각 틀릴 수 있음)

판정 기준은 다음과 같습니다. TorchTPU 행이 같은 런타임의 0.2.0 대조군보다 max(5%, 그 행에서 측정된 spread의 2배)
이상 차이 나면 "움직였다"고 봅니다. 1 ms 미만 행은 p10-p90 구간이 겹치지 않을 때만 움직였다고 봅니다.

- U1: step당 program 수는 그대로다(GPT 1/5/154/438, block 1/4/24/65, MLP forward는 strict eager 12, 나머지 1).
- U2: attention을 뺀 TorchTPU 행은 움직이지 않는다. strict eager와 DeferAndFuse도 SDPA를 호출하므로, 이 둘은
  SDPA op의 device time을 분리한 나머지로 판정한다.
- U3: seq 1024에서 JAX splash < trainer SDPA < JAX default 순서가 유지된다.
- U4: upstream에 올린 네 가지 발견이 그대로다. GELU의 exp/divide lowering, trainer 안에서 splash가 실패하는 것,
  torch.compile SDPA의 cudnn 경로와 copy, warm cache가 excess precision 설정을 무시하는 것.
- U5: fp32 parity가 유지된다.
- U6: DeferAndFuse 분할 규칙 표가 그대로다.
- U7: 기본값 표의 방향이 그대로다. 그 메커니즘도 그대로다(trainer는 bf16 scores, JAX는 fp32 출력 matmul 18개).
- U8: 기본 attention에서 trainer가 jax.jit보다 빠르다. bf16 scores에서는 trainer가 JAX와 10% 이내다.
  torch.compile SDPA는 step의 대부분을 copy에 쓴다.

## 실험 목록 (TPU 작업)

| id | 내용 | 추정 |
|---|---|---:|
| E23 | 새 Colab V5E1 런타임에서 `pip list`, `lscpu`, `nproc`를 확인하고, 버전을 정확히 고정해 설치한 뒤 TPU에서 matmul 한 번 실행 | 0.1 h |
| E25 | 0.3.0에서 `run_all.sh v5e-torchtpu030-<date>` 전체 실행(micro bench, probe, dump, MLP sweep, GPT 전 모드, parity, excess) | 0.7 h |
| E26 | 정리한 follow-up 실행: investigate(1, 2, 6, JAX splash), attn_precision, layout, checks, gpt_defaults, scale, compiled_autograd | 0.45 h |
| E27 | seq 1024에서 trainer SDPA의 kernel 확인(HLO dump, 0.3.0과 0.2.0 둘 다) | 0.05 h |
| C2 | upstream 네 가지 발견 재확인, 0.2.0 positive control 포함. #7280은 torch.compile chain으로 cold off / cold on / warm on 세 가지를 돌림 | 0.15 h |
| E24 | 같은 런타임에서 0.2.0 대조군 1회(0.3.0 실행 뒤): 버전 표에 들어가는 TorchTPU 행 전부 | 0.35 h |

코드 작업(TPU 0 h)은 다음과 같습니다.

- C1: `_meta`에 패키지 버전과 CPU를 기록합니다. 지금은 결과 파일에 버전이 남지 않습니다.
- C3: 버전 비교 표와 JAX drift 열을 만듭니다.
- C4: README와 guide의 Reproduce에 버전 pin을 넣습니다.
- C5: HLO에서 dot 출력 dtype을 세는 스크립트를 만듭니다.
- C6: 중복 stage와 글에 쓰이지 않는 run을 정리합니다.

## Compute cap 제안

- **Colab TPU v5e-1에서 최대 3 h**입니다(추정 1.8 h에 follow-up용 여유 50%, 설치와 업로드 약 0.1 h 포함).
- 이전 Gate A의 "2 h 미만은 묻지 않고 실행" 기준을 넘기 때문에 여기서 승인을 받습니다.
- 계정은 Colab Pro이고 V5E1과 V6E1이 eligible로 나옵니다. 지금 떠 있는 런타임은 없습니다(read-only 호출로 확인).

## Companion repo

- `bzantium/jax-vs-torchtpu`를 그대로 씁니다(비공개 유지). 로컬 branch는 `update/torchtpu-0.3.0`(main에서 분기)입니다.
- `animation`을 포함한 기존 branch는 모두 main에 merge된 상태라 건드린 것이 없습니다.
- 블로그 repo는 Gate A 전에는 수정하지 않았습니다. 승인 후 `update/torchtpu-0.3.0` branch에서 글을 고칩니다.

## Out of scope

- 새 workload, v6e, multi-chip, SimpleFSDP, flex_attention, float8
- JAX 0.12.x와 torch 2.15(아래 질문 1 참고)
- 글에 쓰이지 않는 run: TorchTPU splash를 다른 모드에서 잰 timing, parked된 device-batch 원인 조사, 발산한
  exp-GELU JAX GPT

## Probe 결과 (모두 `results/probe/torchtpu030/`)

- `wheel_diff.txt`: PyPI cp313 wheel 두 개를 sha256으로 검증한 뒤 비교했습니다.
  - XLA 커밋이 바뀌었습니다.
  - Kiln 관련 문자열이 1개에서 813개로 늘었습니다.
  - splash의 `autograd.Function`에는 여전히 `setup_context`가 없습니다(#7278이 그대로일 것).
  - SingleTraceTrainer에서 일반 tensor의 gradient 경로(`func.grad_and_value`)는 바뀌지 않았습니다.
    새로 추가된 코드는 DTensor(SimpleFSDP) 전용입니다.
  - `allow_excess_precision` 쪽 Python 코드는 그대로입니다.
  - GELU와 SDPA lowering은 C++에 있어서 wheel만으로는 확인할 수 없습니다.
- `sdpa_lowering_020_seq256.txt`: 0.2.0의 trainer SDPA는 seq 256에서 이미 XLA op였습니다(Pallas custom call 없음).
  그래서 "짧은 sequence는 XLA SDPA로" 변경은 작은 GPT에는 영향이 적을 것으로 봅니다. seq 1024는 0.2.0 dump가
  없어서 E27로 확인합니다.
- `CHANGELOG_upstream_2026-12-02.md`: DeferAndFuse, strict eager, graph break에 관한 항목은 없습니다.
- 문서: 0.3.0 전용 페이지는 없고(`/en/0.3.0/`은 404) 0.2.0과 latest만 있습니다. execution model 페이지는 0.2.0과
  한 구절(cross-stream dependency)만 다릅니다.
- upstream issue #7277-#7280과 PR #7281/#7282는 모두 open 상태입니다(2026-12-02 확인).
- 설치 함정: jax 0.11.2의 `[tpu]` extra는 libtpu 0.0.48을 pin합니다. torch-tpu는 libtpu 0.0.50 이상을 요구합니다.
  그리고 PyPI의 torch 2.14.1은 CUDA build입니다. 그래서 정확한 설치 명령을 `docs/plan.md`에 적어 두었습니다.
  지금의 unpinned 설치 명령은 jax 0.12.1, torch 2.15.0, torch-tpu 0.3.0을 설치합니다.

## Plan review (round 10)

- 5개 lens의 지적을 합쳐 21건이 나왔고, skeptic 검증 결과 17건 확인, 1건 반박, 3건은 low로 미검증 상태입니다.
- 반영한 주요 수정은 다음과 같습니다.
  - 대조군을 GPT만이 아니라 버전 표에 들어가는 모든 행으로 넓혔습니다.
  - #7280 검사가 compile cache를 꺼 둔 상태라 버그를 재현할 수 없었습니다. FX/AOT cache를 켜고 positive control을
    추가했습니다.
  - 중복 stage와 글에 쓰이지 않는 run을 정리했습니다(2.25 h -> 1.8 h).
  - 가설 U8(headline 수치)을 추가하고, 가설에서 글 문장으로 가는 매핑을 넣었습니다.
- 자세한 내용은 `docs/ledger.md`의 P10-1..20과 `docs/reviews/R10/`에 있습니다.

## 사용자만 답할 수 있는 질문

1. **torch 버전.** 변수 하나만 바꾸려고 torch를 2.14.1로 고정할 계획입니다. 그런데 지금 새로 설치하면 torch 2.15.0이
   깔리고, 0.3.0은 2.15를 정식 빌드로 올렸습니다. 지난번 upstream issue들도 "torch_tpu 0.3.0, torch 2.15.0"으로
   재현했다고 적혀 있습니다. 어느 쪽으로 할까요?
   - (a) 2.14.1로 고정하고, 글에 "2.15는 측정 안 함" 한 구절을 넣는다(추천).
   - (b) 2.15.0 + 0.3.0으로 GPT 전 모드와 block program 수를 추가로 측정한다(+0.3 h).
2. **JAX 버전.** JAX도 0.11.2로 고정합니다(최신은 0.12.1). 괜찮을까요?
3. **cap.** Colab v5e-1에서 최대 3 h면 될까요?
4. **V5E1을 못 잡을 때.** 12월 1일에는 TPU를 잡을 때까지 create_runtime을 수십 번 재시도했습니다(docs/notes.md는 약 20번, docs/known_issues.md는 약 30번으로 기록). 이번에도 V5E1을
   못 잡으면 기다릴 계획입니다. V6E1은 다른 하드웨어라 그대로는 비교할 수 없으므로 쓰지 않겠습니다. 이렇게 하면
   될까요?
5. **0.3.0 재현 기록.** issue들에 적힌 0.3.0 + torch 2.15 재현 run의 결과가 repo에 없습니다. 따로 보관하신 결과가
   있으면 알려 주세요. 없으면 C2에서 새로 확인합니다. Gate B 때 시작한 fresh-clone run(`my-run`)의 결과도 repo에
   없습니다. 이번 E25/E26이 그 역할을 대신합니다.
6. **글 날짜.** 아직 소개 전이니 front matter의 `date`를 0.3.0 개정일로 바꿀까요, 아니면 2026-12-02로 둘까요?
   어느 쪽이든 URL(`/posts/jax-vs-torchtpu/`)은 바뀌지 않습니다.

## 파일

- Brief: ~/project/jax-vs-torchtpu/docs/brief.md (끝의 "Update: TorchTPU 0.3.0")
- Plan: ~/project/jax-vs-torchtpu/docs/plan.md (끝의 "Update" 표)
- Ledger: ~/project/jax-vs-torchtpu/docs/ledger.md (P10-*)
- Journal: ~/project/jax-vs-torchtpu/docs/journal.md (Round 10)
- Probe: ~/project/jax-vs-torchtpu/results/probe/torchtpu030/, 스크립트 ~/project/jax-vs-torchtpu/scripts/probe_torchtpu_diff.sh
- Review: ~/project/jax-vs-torchtpu/docs/reviews/R10/
- 글(수정 안 함): ~/project/bzantium.github.io/_posts/2026-12-02-jax-vs-torchtpu.md
