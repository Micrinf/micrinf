# Linux · NVIDIA GPU

[한국어](#한국어) · [English](#english)

## 한국어

Linux에서는 같은 `micrinf` 명령과 서버가 NVIDIA GPU(CUDA)에서 모델을 실행합니다. API와 연결 방법은 Mac과 같습니다([server.md](server.md), [api.md](api.md)).

**준비물:** RTX 30xx 이상(VRAM 10 GB 이상) · RAM 32 GB · x86_64(AVX2) · NVIDIA 드라이버 525 이상 · 여유 공간 약 34–50 GB(모델에 따라, 기본 3.8-bit는 약 44 GB)

1. **Docker 서버 (권장)** — 서버만 컨테이너에서 실행합니다(NVIDIA Container Toolkit 필요). `micrinf`가 필요할 때 컨테이너를 켜고 `micrinf stop`이 끕니다. 부팅 때 자동으로 켜지지 않으며, 항상 켜 두려면 `~/.micrinf/docker/.env`에 `MICRINF_RESTART=unless-stopped`를 넣으세요. 직접 하려면 [compose.yaml](../docker/compose.yaml) 첫 줄의 안내를 따르세요.
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
   ```
   이미지는 작습니다: 내려받기 약 1 GB(디스크에서 amd64 1.8 GB, arm64 2.5 GB). 비교용으로 쓴 vLLM 이미지는 약 38 GB였습니다. 모델(기본 3.8-bit 약 44 GB, 1.9-bit 약 34 GB, 2.5-bit 약 37 GB, 5.2-bit 약 50 GB)은 따로 받습니다.
2. **또는 로컬 설치** — 명령 하나로 확인·설치·모델 받기(기본 3.8-bit 약 44 GB)까지 합니다. root가 필요 없습니다(Colab 같은 환경 포함).
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
   ```
3. **사용** — 채팅은 `micrinf`, Claude Code는 설정 파일을 만들어 실행합니다(문맥 128K 이상 필요).
   ```sh
   micrinf
   micrinf start && micrinf connect claude-code && claude --settings ~/.micrinf/claude-code.json
   ```
   `micrinf status`가 방식(native·docker·remote)을 보여 줍니다. 다른 곳에서 실행 중인 서버에 붙기만 하려면: `MICRINF_SERVER=http://<host>:8484 micrinf`.

**파일 위치:** 모두 `~/.micrinf` 아래에 있습니다: `bin`, `lib`, `models`, `docker`(Docker 서버 상태), `claude-code.json`. Docker와 설치판이 같은 모델 폴더를 씁니다. 모델만 큰 디스크에 두려면 `MICRINF_MODELS_DIR`을 지정하세요. 네트워크·FUSE 파일 시스템이 아닌 로컬 디스크(ext4/xfs, NVMe 권장)를 쓰세요.

**속도(답변):** RTX 3080 10 GB 약 81–93 tok/s(3.8-bit, MTP 없이; 모델별 수치는 [README](../README.ko.md#rtx-3080-speeds-ko)).

**더 알아보기**
- **동시 요청:** `--max-concurrency N`(RTX 기본값 2). 두 요청이 128K 문맥 하나를 공유하며 번갈아 실행됩니다. `MICRINF_OFFLOAD_SEQS`로 설정을 바꿀 수 있습니다. Mac과 같은 스케줄러입니다: 우선순위(`x-micrinf-priority`), 긴 프롬프트를 읽는 중에도 짧은 질문이 먼저, 답변을 쓰는 동안 긴 프롬프트는 약 절반 속도로 읽기, `micrinf status`의 요청 목록. 함께 쓰는 답변이 4개까지면 한 요청씩 처리할 때와 토큰이 같고, 5개부터는 처리량을 위해 GEMM을 씁니다(`MICRINF_BATCH_GEMM_MIN=0`: 항상 같게). 예전 `--max-batch`는 이 옵션의 별칭입니다. 같은 내용으로 시작하는 요청(Claude Code의 서브에이전트 등)은 그 부분을 한 번만 읽고 메모리를 함께 씁니다.
- **문맥:** RTX에서 `--max-context`의 기본값은 131072입니다. `micrinf context N`으로 재시작 없이 바꿀 수 있습니다.
- **대화 저장:** 다른 대화에 밀려난 대화는 디스크로 옮겨 두고, 서버를 끌 때 최근 대화를 `~/.micrinf/kvcache`(Docker는 `~/.micrinf/docker/kvcache`, 최대 4 GB)에 저장해 다시 켜도 처음부터 읽지 않습니다. 끄려면 `MICRINF_PERSIST_KV_GB=0`.
- Linux에서는 JSON 스키마 출력(`response_format`)과 SSD 문맥(`--kv-tier ssd`)을 아직 지원하지 않습니다.
- **환경 변수:** `MICRINF_HOME`(기본 `~/.micrinf`: 실행 파일·cuBLAS·모델·설정), `MICRINF_MODELS_DIR`(모델만 다른 디스크에), `MICRINF_SERVER`(다른 곳의 서버), `MICRINF_RESIDENCY=resident|offload`.
- **다른 모델:** 가장 작은 1.9비트(품질이 가장 낮음), 2.5비트, 원본에 더 가까운 5.2비트 CUDA판은 `micrinf download --repo Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda`(또는 `1.9bit-Cuda`, `5.2bit-Cuda`; 1.9비트는 v0.4.0부터)로 받고, 처음 실행할 때 고를 수도 있습니다. 고른 모델은 기억해 두고 다음부터 바로 씁니다.
- **Muse Glimmer 1.5 30B:** 세 가지 판이 있습니다. 2.5비트(기본, DFlash2 초안과 함께 10 GB GPU에 들어가며 문맥은 약 32K까지), 2.8비트(12 GB 이상), 원본에 가장 가까운 3.1비트(12–16 GB 이상). `micrinf download --repo Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda`(또는 `2.8bit-Cuda`, `3.1bit-Cuda`)로 받거나 처음 실행할 때 고릅니다(약 11–13 GB). Mac판 폴더도 그대로 실행됩니다. 한 번에 한 요청을 처리하며, 모든 답변(greedy와 샘플링 모두)을 초안으로 추측 디코딩합니다. 문맥은 GPU에 맞는 만큼(`--max-context` 기본) 정해집니다. 이미지 입력은 아직 지원하지 않습니다. RTX 3080에서 2.5비트판은 초당 112 / 149 / 200토큰(한국어 / 영어 / 코드, greedy)으로 답하고 2K 프롬프트를 초당 1,614토큰으로 읽습니다.
- **언어 모드:** 1.9·2.5·3.8·5.2비트 CUDA판은 출력 헤드가 둘이라 `micrinf serve --mode global`(모든 언어, 약 3–5 % 느림)을 고를 수 있습니다. 기본은 `korean`입니다. 파일 형식은 [mul1-format.md](mul1-format.md).
- **문제 해결:** 서버가 시작할 때 드라이버·GPU·cuBLAS·메모리를 확인하고 해결 방법을 알려 줍니다. RTX에서 고정 메모리 오류는 `ulimit -l unlimited`(Docker는 compose가 설정). 다른 GPU용 빌드는 [docker/Dockerfile.cuda](../docker/Dockerfile.cuda)를 참고하세요.

## English

On Linux the same `micrinf` command and server run the model on an NVIDIA GPU (CUDA). The APIs and clients are the same as on the Mac ([server.md](server.md), [api.md](api.md)).

**Requirements:** RTX 30xx or later (10 GB of VRAM or more) · 32 GB of RAM · x86_64 with AVX2 · NVIDIA driver 525 or later · about 34–50 GB of disk depending on the model (the default 3.8-bit: about 44 GB)

1. **Docker server (recommended)** — only the server runs in a container (needs the NVIDIA Container Toolkit). `micrinf` starts the container when needed and `micrinf stop` stops it. It does not start at boot; for an always-on server put `MICRINF_RESTART=unless-stopped` in `~/.micrinf/docker/.env`. By hand: see the top of [compose.yaml](../docker/compose.yaml).
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
   ```
   The image is small: about 1 GB to download (1.8 GB on disk for amd64, 2.5 GB for arm64); the vLLM image we used for comparison was about 38 GB. The model (the default 3.8-bit: about 44 GB; 1.9-bit about 34 GB, 2.5-bit about 37 GB, 5.2-bit about 50 GB) is downloaded separately.
2. **Or a local install** — one command checks the machine, installs, and downloads the model (the default 3.8-bit: about 44 GB). No root needed (works on Colab too).
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
   ```
3. **Use it** — chat with `micrinf`; for Claude Code write its settings file and start it (needs a 128K context or more).
   ```sh
   micrinf
   micrinf start && micrinf connect claude-code && claude --settings ~/.micrinf/claude-code.json
   ```
   `micrinf status` shows the mode (native, docker or remote). To only attach to a server running elsewhere: `MICRINF_SERVER=http://<host>:8484 micrinf`.

**Where things live:** everything is under `~/.micrinf`: `bin`, `lib`, `models`, `docker` (the Docker server's state), `claude-code.json`. Docker and the native install share the model folder. `MICRINF_MODELS_DIR` puts the models on a bigger disk. Use a local disk (ext4/xfs, NVMe preferred), not a network or FUSE file system.

**Speed (answers):** RTX 3080 10 GB about 81–93 tok/s (3.8-bit, without MTP; figures per model in the [README](../README.md#rtx-3080-speeds-en)).

**More**
- **Requests at once:** `--max-concurrency N` defaults to 2 on RTX. The requests take turns and share one 128K context. Set `MICRINF_OFFLOAD_SEQS` to change the default. The Mac's scheduler: priority (`x-micrinf-priority`), a short question goes ahead of a long prompt being read, a long prompt is read at about half speed beside answers being written, the requests in `micrinf status`. Up to 4 answers written together give the same tokens as one at a time; from 5 the passes use GEMMs for throughput (`MICRINF_BATCH_GEMM_MIN=0`: always identical). The former `--max-batch` is an alias of it. Requests that start with the same text (Claude Code's subagents) read that part once and share its memory.
- **Context:** `--max-context` defaults to 131072 on RTX. Use `micrinf context N` to change it without restarting.
- **Conversations kept on disk:** a conversation pushed out by others moves to the disk, and when the server stops the recent conversations are saved to `~/.micrinf/kvcache` (`~/.micrinf/docker/kvcache` with Docker; up to 4 GB), so a restart does not read them again. `MICRINF_PERSIST_KV_GB=0` turns it off.
- JSON-schema output (`response_format`) and the SSD context (`--kv-tier ssd`) are not supported on Linux yet.
- **Environment:** `MICRINF_HOME` (default `~/.micrinf`: binaries, cuBLAS, models, settings), `MICRINF_MODELS_DIR` (the models on another disk), `MICRINF_SERVER` (a server elsewhere), `MICRINF_RESIDENCY=resident|offload`.
- **Other models:** the smallest 1.9-bit (the lowest quality), the 2.5-bit, and the 5.2-bit CUDA model, closer to the original: `micrinf download --repo Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda` (or `1.9bit-Cuda`, `5.2bit-Cuda`; 1.9-bit needs v0.4.0 or later), or pick one at the first run; the choice is remembered.
- **Muse Glimmer 1.5 30B:** three editions: 2.5-bit (the default; fits a 10 GB GPU with its DFlash2 draft, contexts up to about 32K), 2.8-bit (12 GB or more) and 3.1-bit, the closest to the original (12–16 GB or more). `micrinf download --repo Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda` (or `2.8bit-Cuda`, `3.1bit-Cuda`; about 11–13 GB), or pick one at the first run. A folder of a Mac edition runs as well. One request at a time; every answer, greedy or sampled, speculates with the draft. The context is what fits the GPU (the `--max-context` default). Image input is not supported yet. On an RTX 3080 the 2.5-bit edition answers at 112 / 149 / 200 tok/s (Korean / English / code, greedy) and reads a 2K prompt at 1,614 tok/s.
- **Language mode:** the 1.9, 2.5, 3.8 and 5.2-bit CUDA models carry two output heads: `micrinf serve --mode global` (all languages, about 3–5 % slower) selects the full vocabulary; the default is `korean`. File format: [mul1-format.md](mul1-format.md).
- **Troubleshooting:** the server checks the driver, GPU, cuBLAS and memory at start and says what to do. Pinned-memory errors on an RTX GPU: `ulimit -l unlimited` (compose sets it for Docker). Builds for other GPUs: see [docker/Dockerfile.cuda](../docker/Dockerfile.cuda).
