# Linux · NVIDIA GPU

[한국어](#한국어) · [English](#english)

## 한국어

Linux에서는 같은 `micrinf` 명령과 서버가 NVIDIA GPU(CUDA)에서 모델을 실행합니다. API와 연결 방법은 Mac과 같습니다([server.md](server.md), [api.md](api.md)).

**준비물:** RTX 30xx 이상(VRAM 10 GB 이상) · RAM 32 GB · x86_64(AVX2) · NVIDIA 드라이버 525 이상 · 여유 공간 약 43 GB — 또는 Jetson Thor(JetPack 7)

1. **Docker 서버 (권장)** — 서버만 컨테이너에서 실행합니다(NVIDIA Container Toolkit 필요). `micrinf`가 필요할 때 컨테이너를 켜고 `micrinf stop`이 끕니다. 부팅 때 자동으로 켜지지 않으며, 항상 켜 두려면 `~/.micrinf/docker/.env`에 `MICRINF_RESTART=unless-stopped`를 넣으세요. 직접 하려면 [compose.yaml](../docker/compose.yaml) 첫 줄의 안내를 따르세요.
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
   ```
   이미지는 작습니다: 내려받기 약 1 GB(디스크에서 amd64 1.8 GB, arm64 2.5 GB). 비교용으로 쓴 vLLM 이미지는 약 38 GB였습니다. 모델(약 43 GB)은 따로 받습니다.
2. **또는 로컬 설치** — 명령 하나로 확인·설치·모델 받기(약 43 GB)까지 합니다. root가 필요 없습니다(Colab 같은 환경 포함).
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

**속도(답변):** Jetson Thor 약 83 tok/s(`--mtp 0` 약 65), `--max-batch auto`로 32개 동시 요청 시 합계 약 230 tok/s · RTX 3080 10 GB 약 60–80 tok/s.

**더 알아보기**
- **서버 옵션:** `micrinf start -- --max-context 131072`, 여러 요청을 함께 처리하려면 `--max-batch auto`(Thor; 프롬프트 캐시 없음). Linux에서는 JSON 스키마 출력(`response_format`)을 아직 지원하지 않습니다. 0.2.0의 동시 요청(`--max-concurrency`), 디스크에 저장되는 대화, `--kv-tier ssd`는 아직 Mac 전용입니다(Linux는 0.1.2와 같음).
- **환경 변수:** `MICRINF_HOME`(기본 `~/.micrinf`: 실행 파일·cuBLAS·모델·설정), `MICRINF_MODELS_DIR`(모델만 다른 디스크에), `MICRINF_SERVER`(다른 곳의 서버), `MICRINF_RESIDENCY=resident|offload`.
- **문제 해결:** 서버가 시작할 때 드라이버·GPU·cuBLAS·메모리를 확인하고 해결 방법을 알려 줍니다. RTX에서 고정 메모리 오류는 `ulimit -l unlimited`(Docker는 compose가 설정). 다른 GPU용 빌드는 [docker/Dockerfile.cuda](../docker/Dockerfile.cuda)를 참고하세요.

## English

On Linux the same `micrinf` command and server run the model on an NVIDIA GPU (CUDA). The APIs and clients are the same as on the Mac ([server.md](server.md), [api.md](api.md)).

**Requirements:** RTX 30xx or later (10 GB of VRAM or more) · 32 GB of RAM · x86_64 with AVX2 · NVIDIA driver 525 or later · about 43 GB of disk — or Jetson Thor (JetPack 7)

1. **Docker server (recommended)** — only the server runs in a container (needs the NVIDIA Container Toolkit). `micrinf` starts the container when needed and `micrinf stop` stops it. It does not start at boot; for an always-on server put `MICRINF_RESTART=unless-stopped` in `~/.micrinf/docker/.env`. By hand: see the top of [compose.yaml](../docker/compose.yaml).
   ```sh
   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
   ```
   The image is small: about 1 GB to download (1.8 GB on disk for amd64, 2.5 GB for arm64); the vLLM image we used for comparison was about 38 GB. The model (about 43 GB) is downloaded separately.
2. **Or a local install** — one command checks the machine, installs, and downloads the model (about 43 GB). No root needed (works on Colab too).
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

**Speed (answers):** Jetson Thor about 83 tok/s (about 65 with `--mtp 0`), about 230 tok/s in total for 32 requests with `--max-batch auto` · RTX 3080 10 GB about 60–80 tok/s.

**More**
- **Serve options:** `micrinf start -- --max-context 131072`; `--max-batch auto` answers many requests together (Thor; no prompt cache). JSON-schema output (`response_format`) is not supported on Linux yet. The 0.2.0 additions (`--max-concurrency`, conversations kept on disk, `--kv-tier ssd`) are Mac-only for now; Linux works as in 0.1.2.
- **Environment:** `MICRINF_HOME` (default `~/.micrinf`: binaries, cuBLAS, models, settings), `MICRINF_MODELS_DIR` (the models on another disk), `MICRINF_SERVER` (a server elsewhere), `MICRINF_RESIDENCY=resident|offload`.
- **Troubleshooting:** the server checks the driver, GPU, cuBLAS and memory at start and says what to do. Pinned-memory errors on an RTX GPU: `ulimit -l unlimited` (compose sets it for Docker). Builds for other GPUs: see [docker/Dockerfile.cuda](../docker/Dockerfile.cuda).
