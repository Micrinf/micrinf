<a id="top"></a>
<p align="center"><img src="assets/logo.png" alt="Micrinf" width="140"></p>

<h1 align="center">Micrinf</h1>

<p align="center">
  <b>클라우드 결제 없이, 내 컴퓨터에서 돌리는 35B AI · 중국어·일본어 섞임 없이</b><br>
  <sub>Apple M5 Mac (32 GB) · Linux NVIDIA (Jetson Thor, RTX)</sub>
</p>

<p align="center">
  <a href="https://github.com/Micrinf/micrinf/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Micrinf/micrinf?label=release"></a>
  <img alt="Platform" src="https://img.shields.io/badge/macOS%2026-Apple%20M5-black">
  <img alt="Linux CUDA" src="https://img.shields.io/badge/Linux-CUDA-76B900">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac"><img alt="Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-Qwen4--35B--A3B-yellow"></a>
</p>

<p align="center"><b>한국어</b> · <a href="#english">English</a></p>

---

### 왜 Micrinf인가요?

- **가볍고 빠름:** Rust로 만든 최소 기능 런타임 · 런타임 7~38 MB, Docker 이미지 약 1 GB (vLLM 이미지는 약 38 GB)
  - M5 Mac 32 GB에서 기본 3.8비트 모델로 초당 약 64~75토큰 (DFlash 2 추측 디코딩, 기본) · 약 5초 만에 시작
- **채팅과 에이전트를 함께:** 앱 채팅, Claude Code와 서브 에이전트 등 최대 4개를 동시에
- **긴 문맥 64K~1M:** 재시작 없이 늘리기 · 메모리 안 최대 288K (32 GB Mac 기준) · SSD 페이지 캐시로 512K~1M (선택)
- **한국어·영어·코드 최적화:** 이 기준으로 직접 계층형 양자화 · 한국어 답에 중국어·일본어 섞임 없음
  - 원본(BF16)과 같은 수준: KMMLU-Pro 66.0% / MMLU-Pro 82.0% (원본 67.8 / 81.2, 생각 끔; 이전 3.8비트 모델; 재측정 예정)
- **채팅과 개발 도구:** 앱으로 바로 채팅하거나, 클릭 한 번으로 Claude Code·Zed의 로컬 AI로

<table>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/chat.png" alt="채팅"><br><sub><b>채팅 앱</b><br>설치하고 바로 대화</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/claude-code.png" alt="Claude Code"><br><sub><b>Claude Code</b><br>API 비용 없이 로컬 코딩</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/zed.png" alt="Zed"><br><sub><b>Zed</b><br>에디터의 로컬 에이전트</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/menubar.png" alt="메뉴 막대"><br><sub><b>메뉴 막대</b><br>상태와 메모리를 한눈에</sub></td>
</tr>
</table>

---

### 시작하기

#### Mac

**준비물** · Apple M5 이상 · macOS 26 · 기본 모델 기준 메모리 32 GB, 여유 공간 약 46 GB

1. **앱 설치** — 터미널에 아래 명령을 입력하거나 [Releases](https://github.com/Micrinf/micrinf/releases)에서 **Micrinf.dmg**를 받습니다.
   ```sh
   brew tap micrinf/tap && brew trust micrinf/tap
   brew install --cask micrinf
   open -a Micrinf
   ```
   <details>
   <summary>터미널 여는 법 · Homebrew 설치</summary>

   - **터미널 여는 법:** ⌘ Space(Spotlight)에서 "터미널"을 입력하거나, 응용 프로그램 › 유틸리티 › 터미널을 엽니다.
   - **Homebrew가 없다면** 먼저 설치합니다 ([brew.sh](https://brew.sh)). 설치가 끝나면 안내대로 `brew` 명령을 연결합니다(아래 두 번째 줄):
     ```sh
     /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
     echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile && eval "$(/opt/homebrew/bin/brew shellenv)"
     ```

   </details>

2. **모델 받기** — 2.5비트(37.8 GB), 3.8비트(기본, 44.8 GB), 5.2비트(50.5 GB) 중 하나를 고르고 **다운로드**를 누릅니다. [모델별 속도 비교](#mac-speeds-ko)
3. **사용 시작** — 바로 채팅하거나, 앱의 **설정 › 다른 앱 연결**에서 Claude Code·Zed를 연결합니다.

#### Linux · NVIDIA (Jetson Thor, RTX 30xx 이상)

**준비물:** RTX 30xx 이상(VRAM 10 GB 이상) · RAM 32 GB · x86_64(AVX2) · NVIDIA 드라이버 525 이상 · 여유 공간 약 43 GB — 또는 Jetson Thor(JetPack 7)

- **Docker 서버 (권장)** — 서버만 컨테이너에서 실행합니다(이미지 약 1 GB, NVIDIA Container Toolkit 필요). 호스트의 `micrinf`가 컨테이너를 켜고 끄며, 로컬 설치와 같은 모델 폴더를 씁니다.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
  ```
- **로컬 설치** — `micrinf` 명령과 서버를 `~/.micrinf`에 직접 설치하고 모델을 받습니다(root 필요 없음). 채팅은 `micrinf`, 서버는 `micrinf start`.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
  ```
- 자세한 내용: [docs/cuda.md](docs/cuda.md)
- 새 형식으로 만든 모델 파일(fmt2 전문가 레코드, INT8 임베딩, 양자화한 MTP 헤드)은 0.2.6 이상이 필요합니다. 지금 배포 중인 3.8bit 모델은 이전 버전에서도 그대로 동작합니다.

### 플랫폼별

| | Mac (M5, 32 GB) | Jetson Thor | RTX 3080 (10 GB) |
|---|---|---|---|
| 설치 | 앱 (brew · dmg) | Docker 서버 · 로컬 설치 | Docker 서버 · 로컬 설치 |
| 실행 방식 | 필요한 부분만 메모리, 나머지는 SSD | 모든 expert를 통합 메모리에 | expert는 RAM, 필요한 것만 VRAM |
| 답변 속도 (혼자) | 약 64~75 tok/s (DFlash 2) | 약 83 tok/s | 약 60~80 tok/s |
| 동시 요청 | 최대 4 | 기본 4 · 최대 32 | 2 |
| 최대 문맥 | 288K (SSD로 1M) | 256K (실험적으로 1M) | 128K |
| 메모리 | 약 22 GB (64K) | 약 59 GB (통합 메모리) | VRAM 10 GB · RAM 약 19 GB |

Linux에서도 동시 요청(우선순위), 공유 프롬프트, 디스크에 저장되는 대화를 씁니다. RTX 3080에서도 같은 내용으로 시작하는 요청은 그 부분을 함께 씁니다(같은 20K 프롬프트의 두 번째 요청이 0.75초 만에 시작). SSD 문맥(메모리 초과)은 Mac 전용입니다.

<a id="mac-speeds-ko"></a>

### Mac 모델별 속도

기본 모델은 **3.8비트**입니다. 2.5비트와 5.2비트는 v0.3.1부터 선택할 수 있습니다. 아래 수치는 메모리 32GB인 M5 MacBook Air에서 요청 하나를 처리할 때의 속도입니다. 단위는 초당 토큰입니다.

| 모델 | 입력 2K | 입력 20K | 한국어 생성 | 영어 생성 | 코드 생성 |
|:--|--:|--:|--:|--:|--:|
| [2.5비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac) | 1,110 | 1,003 | **65.8** | **69.4** | **92.5** |
| **[3.8비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) · 기본** | 1,127 | 1,071 | 64.3 | 67.6 | 74.7 |
| [5.2비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac)¹ | 1,119 | 1,002 | 51.2 | 53.6 | 63.6 |

입력은 프롬프트를 읽는 속도, 생성은 첫 토큰 이후 답변을 쓰는 속도입니다. 생각을 끄고 DFlash 2 그리디로 512토큰씩 생성했습니다. 장시간 사용하면 발열에 따라 속도가 낮아집니다.

¹ 5.2비트는 메모리 48 GB 이상인 Mac에 권장합니다. 32GB에서는 문맥 8K, 단일 요청으로 생성을 확인했습니다. 메모리를 더 사용하는 설정에서는 구동이 제한될 수 있습니다.

<details>
<summary>샘플링과 MTP 속도 · 측정 방법</summary>

| 모델 | 생성 방식 | 한국어 | 영어 | 코드 |
|:--|:--|--:|--:|--:|
| 2.5비트 | DFlash 2 샘플링 | 55.9 | 64.5 | 77.2 |
| 3.8비트 | DFlash 2 샘플링 | 64.4 | 61.7 | 70.2 |
| 5.2비트 | DFlash 2 샘플링 | 50.3 | 56.0 | 63.7 |
| 2.5비트 | MTP 그리디 | 64.5 | 66.4 | 68.5 |
| 3.8비트 | MTP 그리디 | 54.7 | 56.0 | 56.4 |

- 입력은 동일한 2,048토큰과 20,480토큰을 각각 2,048토큰씩 처리했습니다. 입력과 생성은 따로 측정했습니다.
- 생성은 한국어와 영어로 해시맵을 설명하고 Python 날짜 파서를 작성하는 세 가지 과제로 측정했습니다. 샘플링은 온도 0.7, top-p 0.8, top-k 20으로 설정했습니다.
- 3.8비트는 v0.3.0 실측값입니다. 5.2비트 MTP는 32GB 기본 서버의 메모리 검사를 통과하지 못해 표에서 제외했습니다.

</details>

### 다른 방법과 비교

| Mac (같은 M5 MacBook Air 32 GB) | llama.cpp + Unsloth UD-IQ4_XS | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) |
|---|---|---|
| 답변 속도 | 33 tok/s (MTP 41) | **약 64~75 tok/s** (DFlash 2) |
| 첫 토큰 2K / 20K | 5.5초 / 60초 | **2.0초 / 19초** (이전 3.8비트 모델; 재측정 예정) |
| 크기 (n-gram 제외, MTP 포함) | 20.5 GB | 20.6 GB |

| RTX 3080 10 GB + RAM 32 GB | [Strata](https://github.com/Niko1221/Strata) Compact | Strata Compact-v3 | Strata Balanced | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) |
|---|---|---|---|---|
| 크기 (n-gram·MTP 제외) | 11.5 GB | 15.3 GB | 22.6 GB | 20.0 GB |
| 답변 속도 | 73–79 tok/s | 34–49 tok/s | 20–22 tok/s | **75–79 tok/s** |
| 첫 토큰 8K / 16K | 7.9초 / 15.8초 | 23.2초 / 45.0초 | 45.5초 / 89.1초 | **4.9초 / 9.3초** |
| 원본과의 차이 KL (한국어 / 영어 / 코드) | 0.92 / 0.34 / 0.15 | 0.31 / 0.24 / 0.068 | 0.098 / 0.032 / 0.018 | **0.057 / 0.029 / 0.012** |
| GSM8K (100문항) | 90 % | 89 % | 96 % | 95 % |
| KMMLU-Pro (100문항) | 60 % | 63 % | 67 % | 62 % |
| 한국어 답의 한자 (6개 질문) | 69자 | 34자 | 44자 | **0자** |

- 모두 RTX 3080에서 같은 프롬프트·같은 문항으로 MTP 없이, 생각 끔으로 측정했습니다. Strata는 v0.2.29의 기본 설정입니다. 100문항은 ±5 %p 정도의 오차가 있습니다.
- KL은 원본(BF16)과의 다음 토큰 분포 차이로, 낮을수록 원본에 가깝습니다(한국어·영어·코드 문서 12개, 같은 문서와 같은 기준).

<details>
<summary><b>설치·연결 팁 (처음 열 때 보안 경고 · Claude Code · 모델 · 터미널 명령)</b></summary>

- **앱이 열리지 않을 때:** Apple 서명이 없는 앱이라 경고가 뜨면 **시스템 설정 › 개인정보 보호 및 보안 › 그래도 열기**를 누릅니다. 빌드된 앱이라 Rust 설치는 필요 없습니다.
- **Claude Code:** 앱이 만들어 두는 설정 파일로 실행합니다. 문맥은 128K 이상이 필요합니다(앱이 이 Mac의 최대치를 추천합니다).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  첫 질문은 Claude Code의 시스템 프롬프트(약 20K 토큰)를 읽느라 20초 안팎이 걸리고, 이후에는 2–8초 안에 답합니다.
  셸 명령은 macOS 샌드박스 안에서 묻지 않고 실행됩니다(쓰기는 프로젝트 폴더 안, 네트워크는 패키지 저장소만). 프로젝트 편집은 자동 승인되고, 샌드박스 밖이 필요한 명령은 물어봅니다. auto mode와 웹 검색은 Claude 모델이 필요해서 쓰지 않습니다.
- **모델 선택** — 세 모델 모두 korean 모드와 global 모드를 지원합니다. 5.2비트는 메모리 48 GB 이상을 권장합니다. 앱의 **설정 › 모델**이나 터미널의 `micrinf download --help`에서 확인하세요.
- **업데이트 알림:** 앱과 `micrinf`가 하루 한 번 api.github.com에 새 버전이 있는지 묻고(버전 정보만 보냄), 있으면 업그레이드 방법(`brew upgrade --cask micrinf`)을 알려 줍니다. 자동으로 받거나 설치하지 않습니다. 끄기: **설정 › 업데이트** 또는 `MICRINF_NO_UPDATE_CHECK=1`.
- **터미널 명령 `micrinf`:** 채팅 `micrinf`, 한 번 묻기 `micrinf -p "질문"`, 서버 `micrinf start | stop`, 모델 받기 `micrinf download`. brew로 설치하면 바로 쓸 수 있고, dmg로 설치했다면 한 번 연결합니다: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

<details>
<summary><b>알아 둘 점 (지원 범위 · 생각 모드 · 동시 요청 · 대화 저장 · SSD 모드 · 만든 방식)</b></summary>

- **지원 범위:** 텍스트 전용(이미지 입력 없음)이며 한국어와 영어를 지원합니다.
- **생각 모드:** 기본은 빠른 생각 끔입니다. 어려운 질문은 생각 모드(앱 메뉴, 터미널은 `/effort high`)가 더 정확합니다.
- **동시에 최대 4개** — 앱·Zed·Claude Code의 요청을 함께 처리합니다. 앱의 **설정 › 동시 요청**에서 개수를 조절할 수 있습니다.
- **대화 저장:** 다른 대화에 밀려난 대화는 버리지 않고 SSD로 옮겨 두고, 최근 대화는 서버를 끌 때 `~/.micrinf/kvcache`(최대 4 GB)에 저장해 다시 켜도 처음부터 읽지 않습니다. 저장을 끄려면 `MICRINF_PERSIST_KV_GB=0`으로 서버를 시작합니다.
- **만든 방식:** Rust와 Apple Metal로 개인 사용자에게 꼭 필요한 기능만 담아 직접 만들었습니다. 한국어·영어·코드 기준으로 중요도에 따라 계층형 양자화(expert 평균 약 3.8비트, 나머지 층 INT8)를 하고, 필요한 부분만 메모리에 두고 나머지는 SSD에서 읽어 적은 메모리로 원본에 가까운 품질을 냅니다. 반복과 언어 혼용을 막는 장치도 넣었습니다.
- **메모리 초과 (SSD)** (실험적, 기본 꺼짐): 32 GB Mac에서도 **설정 › 메모리 초과 (SSD)**를 켜면 512K·1M 문맥을 쓸 수 있습니다. 문맥의 일부를 SSD에 둡니다(디스크 512K 약 5.7 GB, 1M 약 11 GB, 대화가 끝나면 지움). 메모리를 넘는 대화는 혼자 처리되고(다른 요청은 기다림, 그 밖에는 평소처럼 함께 처리), 긴 프롬프트를 처음 읽는 데 오래 걸립니다(512K 약 20분 측정, 1M 약 45–55분 추정). 그 뒤 답변은 512K에서 약 20 tok/s(측정), 1M에서 약 17–19 tok/s(추정)이고, 이어지는 질문은 몇 초 안에 시작합니다. 답은 메모리에 있는 부분을 보고 만들므로 메모리가 충분한 Mac과 조금 다를 수 있습니다([docs/server.md](docs/server.md#contexts-beyond-memory-experimental)).

</details>

<details>
<summary><b>성능과 상세 정보</b></summary>

기본 3.8비트 모델, M5 MacBook Air 32 GB 기준(식은 상태, 그리디, 512토큰): 답변 영어 / 한국어 / 코드 약 68 / 64 / 75 tok/s (DFlash 2, 기본; MTP 헤드로는 56 / 55 / 56; 오래 쓰면 발열로 느려짐: 약 30~35, 이전 3.8비트 모델; 재측정 예정), 읽기 약 1,100 tok/s, 시작 4–8초, 메모리 약 22 GB (기본 64K · 동시 요청 4).

| 정확도 (생각 끔, 같은 문항·같은 조건; 이전 3.8비트 모델; 재측정 예정) | 원본 BF16 | **Micrinf** |
|---|---|---|
| KMMLU-Pro (한국어 전문 지식, 500문항) | 67.8 % | **66.0 %** |
| MMLU-Pro (영어 지식, 500문항) | 81.2 % | **82.0 %** |
| IFEval (지시 따르기, strict / loose) | 79.0 / 81.7 % | **78.8 / 83.3 %** |
| CRUXEval-O (코드 실행 결과 예측, temp 0) | 61.8 % | **63.3 %** |

- 같은 조건: 엔진 보조 장치(시스템 힌트, 언어 전환 패널티, 반복 방지) 끔, Qwen 공식 샘플링, 원본 BF16은 vLLM. 모든 항목이 원본과 오차 범위 안입니다.
- 원본과의 차이(KL): 한국어 0.039 · 영어 0.021 · 코드 0.011. 한자를 유도하는 질문을 포함한 45문항에서 한자·가나 0(이전 3.8비트 모델; 재측정 예정).
- 더 긴 문맥은 메모리가 큰 Mac에서 가능합니다(추정): 512K는 36 GB, 1M은 48 GB 이상.

</details>

[서버·CLI](docs/server.md) · [Linux·NVIDIA](docs/cuda.md) · [API·연결](docs/api.md) · [소스에서 빌드](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · 만든 사람: [guswns531](https://github.com/guswns531) · 모델: Qwen 팀 · Claude (Anthropic)의 도움을 받아 개발

---

<a id="english"></a>
<p align="center"><a href="#top">한국어</a> · <b>English</b></p>

### Why Micrinf?

- **Light and fast:** a minimal runtime written in Rust · 7–38 MB of runtime, a Docker image of about 1 GB (the vLLM image is about 38 GB)
  - about 64–75 tokens/s on a 32 GB M5 Mac (DFlash 2 speculative decoding, the default) · starts in about 5 s
- **Chat and agents at once:** the app chat, Claude Code and its subagents, up to 4 requests together
- **Long context, 64K–1M:** grow it without a restart · up to 288K in memory (on a 32 GB M5 Mac) · 512K–1M with an SSD page cache (opt-in)
- **Tuned for Korean, English and code:** our own tiered quantization on that basis · no Chinese or Japanese in Korean answers
  - on par with the original (BF16): KMMLU-Pro 66.0% / MMLU-Pro 82.0% (original 67.8 / 81.2, thinking off; previous 3.8-bit model; re-measurement pending)
- **Chat and dev tools:** chat in the app, or one click to use it as the local AI of Claude Code and Zed

<table>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/chat.png" alt="Chat"><br><sub><b>Chat app</b><br>talk right after install</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/claude-code.png" alt="Claude Code"><br><sub><b>Claude Code</b><br>local coding, no API bill</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/zed.png" alt="Zed"><br><sub><b>Zed</b><br>a local agent in your editor</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/menubar.png" alt="Menu bar"><br><sub><b>Menu bar</b><br>status and memory at a glance</sub></td>
</tr>
</table>

### Getting started

#### Mac

**Requirements** · Apple M5 or later · macOS 26 · 32 GB of memory and about 46 GB of free disk space for the default model

1. **Install the app** — run the commands below, or download **Micrinf.dmg** from [Releases](https://github.com/Micrinf/micrinf/releases).
   ```sh
   brew tap micrinf/tap && brew trust micrinf/tap
   brew install --cask micrinf
   open -a Micrinf
   ```
   <details>
   <summary>Opening Terminal · installing Homebrew</summary>

   - **Opening Terminal:** press ⌘ Space (Spotlight) and type "Terminal", or open Applications › Utilities › Terminal.
   - **No Homebrew yet?** Install it first ([brew.sh](https://brew.sh)), then put `brew` on your PATH as the installer says (the second line):
     ```sh
     /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
     echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile && eval "$(/opt/homebrew/bin/brew shellenv)"
     ```

   </details>

2. **Get the model** — Choose 2.5-bit (37.8 GB), 3.8-bit (default, 44.8 GB) or 5.2-bit (50.5 GB) and click **Download**. [Compare Mac speeds](#mac-speeds-en)
3. **Start** — chat right away, or connect Claude Code and Zed in the app's **Settings › Connect other apps**.

#### Linux · NVIDIA (Jetson Thor, RTX 30xx or later)

**You need:** RTX 30xx or later (10 GB of VRAM or more) · 32 GB of RAM · x86_64 with AVX2 · NVIDIA driver 525 or later · about 43 GB of disk — or Jetson Thor (JetPack 7)

- **Docker server (recommended)** — only the server runs in a container (an image of about 1 GB; needs the NVIDIA Container Toolkit). The host's `micrinf` starts and stops it, with the same model folder as the local install.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
  ```
- **Local install** — installs the `micrinf` command and the server into `~/.micrinf` and downloads the model (no root needed). Chat with `micrinf`, start the server with `micrinf start`.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
  ```
- Details: [docs/cuda.md](docs/cuda.md)
- Model files in the newer formats (fmt2 expert records, an INT8 embedding, a quantized MTP head) need 0.2.6 or later. The published 3.8bit model works with earlier versions as before.

### By platform

| | Mac (M5, 32 GB) | Jetson Thor | RTX 3080 (10 GB) |
|---|---|---|---|
| Install | app (brew · dmg) | Docker server · local install | Docker server · local install |
| How it runs | only what is needed in memory, the rest on the SSD | every expert in unified memory | experts in RAM, only those needed in VRAM |
| Answer speed (alone) | about 64–75 tok/s (DFlash 2) | about 83 tok/s | about 60–80 tok/s |
| Requests at once | Up to 4 | Default 4 · up to 32 | 2 |
| Largest context | 288K (1M with the SSD) | 256K (1M, experimental) | 128K |
| Memory | about 22 GB (64K) | about 59 GB (unified) | 10 GB of VRAM · about 19 GB of RAM |

Linux has requests at once (by priority), shared prompts and conversations kept on disk too; on an RTX 3080, requests that start with the same text share that part as well (the second request with the same 20K-token prompt starts after 0.75 s). The SSD context (beyond memory) is Mac-only.

<a id="mac-speeds-en"></a>

### Mac model speeds

**3.8-bit** is the default. The 2.5-bit and 5.2-bit editions are selectable in v0.3.1 and later. The figures below are tokens per second for a single request on a 32 GB M5 MacBook Air.

| Model | Prefill 2K | Prefill 20K | Korean | English | Code |
|:--|--:|--:|--:|--:|--:|
| [2.5-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac) | 1,110 | 1,003 | **65.8** | **69.4** | **92.5** |
| **[3.8-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) · default** | 1,127 | 1,071 | 64.3 | 67.6 | 74.7 |
| [5.2-bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac)¹ | 1,119 | 1,002 | 51.2 | 53.6 | 63.6 |

Prefill measures prompt processing. The last three columns measure generation after the first token with DFlash 2, greedy decoding, thinking off and 512 generated tokens. Sustained workloads can slow down as the Mac warms up.

¹ We recommend 48 GB or more for the 5.2-bit edition. On the 32 GB test machine, generation used an 8K context. Settings that need more memory may exceed the GPU budget.

<details>
<summary>Sampling, MTP and methodology</summary>

| Model | Generation | Korean | English | Code |
|:--|:--|--:|--:|--:|
| 2.5-bit | DFlash 2 sampling | 55.9 | 64.5 | 77.2 |
| 3.8-bit | DFlash 2 sampling | 64.4 | 61.7 | 70.2 |
| 5.2-bit | DFlash 2 sampling | 50.3 | 56.0 | 63.7 |
| 2.5-bit | MTP greedy | 64.5 | 66.4 | 68.5 |
| 3.8-bit | MTP greedy | 54.7 | 56.0 | 56.4 |

- Prefill was timed separately using the same 2,048 and 20,480 input tokens in chunks of 2,048.
- The prompts asked for a hash map explanation in Korean and English and a Python date parser. Sampling used temperature 0.7, top-p 0.8 and top-k 20.
- The 3.8-bit measurements are from v0.3.0. The 5.2-bit MTP configuration exceeded the default memory budget on this Mac.

</details>

### Compared with other ways to run it

| Mac (the same M5 MacBook Air, 32 GB) | llama.cpp + Unsloth UD-IQ4_XS | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) |
|---|---|---|
| Answer speed | 33 tok/s (MTP 41) | **about 64–75 tok/s** (DFlash 2) |
| First token at 2K / 20K | 5.5 s / 60 s | **2.0 s / 19 s** (previous 3.8-bit model; re-measurement pending) |
| Size (without the n-gram table, with MTP) | 20.5 GB | 20.6 GB |

| RTX 3080 10 GB + 32 GB of RAM | [Strata](https://github.com/Niko1221/Strata) Compact | Strata Compact-v3 | Strata Balanced | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) |
|---|---|---|---|---|
| Size (without the n-gram table and MTP) | 11.5 GB | 15.3 GB | 22.6 GB | 20.0 GB |
| Answer speed | 73–79 tok/s | 34–49 tok/s | 20–22 tok/s | **75–79 tok/s** |
| First token at 8K / 16K | 7.9 s / 15.8 s | 23.2 s / 45.0 s | 45.5 s / 89.1 s | **4.9 s / 9.3 s** |
| KL against the original (Korean / English / code) | 0.92 / 0.34 / 0.15 | 0.31 / 0.24 / 0.068 | 0.098 / 0.032 / 0.018 | **0.057 / 0.029 / 0.012** |
| GSM8K (100 questions) | 90 % | 89 % | 96 % | 95 % |
| KMMLU-Pro (100 questions) | 60 % | 63 % | 67 % | 62 % |
| Hanja in Korean answers (6 prompts) | 69 | 34 | 44 | **0** |

- All on an RTX 3080 with the same prompts and questions, without MTP, thinking off; Strata v0.2.29 with its defaults. 100 questions carry about ±5 points of noise.
- KL is the difference from the original (BF16) next-token distribution, lower is closer (12 Korean, English and code documents, the same for all).

<details>
<summary><b>Tips (first-launch warning · Claude Code · model · terminal command)</b></summary>

- **If the app won't open:** it is not signed by Apple; open **System Settings › Privacy & Security › Open Anyway**. It is prebuilt, so no Rust is needed.
- **Claude Code:** run it with the settings file the app keeps. It needs a context of 128K or more (the app recommends this Mac's maximum).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  The first question takes about 20 s while Claude Code's system prompt (about 20K tokens) is read; later ones start in 2–8 s.
  Shell commands run in the macOS sandbox without a prompt (writes inside the project, network only to package registries); project edits are accepted, and a command that has to leave the sandbox asks. Auto mode and web search need a Claude model, so they are off.
- **Model choice** — All three models support both korean and global modes. We recommend 48 GB or more for 5.2-bit. See **Settings › Model** or `micrinf download --help`.
- **Update notice:** once a day the app and `micrinf` ask api.github.com whether a newer release exists (sending only the version) and, if so, show how to upgrade (`brew upgrade --cask micrinf`). Nothing is downloaded or installed. Turn it off in **Settings › Updates** or with `MICRINF_NO_UPDATE_CHECK=1`.
- **The `micrinf` terminal command:** chat `micrinf`, ask once `micrinf -p "question"`, server `micrinf start | stop`, get the model `micrinf download`. Ready after a brew install; after a dmg install, link it once: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

<details>
<summary><b>Good to know (scope · thinking · requests at once · saved conversations · SSD mode · how it is made)</b></summary>

- **Scope:** text only (no image input); Korean and English.
- **Thinking mode:** the default is fast, with thinking off. Hard questions are more accurate with thinking on (the app menu, or `/effort high` in the terminal).
- **Up to 4 at once** — Adjust the number of requests from the app, Zed and Claude Code in **Settings › Requests at once**.
- **Saved conversations:** a conversation pushed out by others is moved to the SSD instead of dropped, and recent conversations are saved in `~/.micrinf/kvcache` (up to 4 GB) when the server stops, so they resume after a restart without being read again. Start the server with `MICRINF_PERSIST_KV_GB=0` to turn the saving off.
- **How it is made:** written in Rust and Apple Metal with only the essentials a personal user needs. Tiered quantization by importance for Korean, English and code (about 3.8 bits per expert weight on average; the other layers INT8), with only what is needed in memory and the rest read from the SSD, gives quality close to the original in little memory. Guards against repetition and language mixing are built in.
- **Beyond memory (SSD)** (experimental, off by default): on a 32 GB Mac, **Settings › Beyond memory (SSD)** allows 512K and 1M contexts. Part of the context is kept on the SSD (about 5.7 GB of disk at 512K, 11 GB at 1M, deleted when the conversation ends). A conversation that does not fit in memory runs alone (other requests wait; otherwise they run side by side as usual), and reading a long prompt the first time is slow (512K: about 20 minutes, measured; 1M: about 45–55 minutes, estimated). Answers then come at about 20 tok/s at 512K (measured) and about 17–19 tok/s at 1M (estimated), and a follow-up question starts within seconds. Answers look at the parts held in memory, so they can differ slightly from a Mac with enough memory ([docs/server.md](docs/server.md#contexts-beyond-memory-experimental)).

</details>

<details>
<summary><b>Performance and details</b></summary>

Default 3.8-bit model on a 32 GB M5 MacBook Air (cool, greedy, 512 tokens): answers about 68 / 64 / 75 tok/s in English / Korean / code (DFlash 2, the default; 56 / 55 / 56 with the MTP head; slower in long sessions due to heat: about 30–35, previous 3.8-bit model; re-measurement pending), reading about 1,100 tok/s, start-up 4–8 s, about 22 GB of memory (64K default, 4 requests at once).

| Accuracy (thinking off, same questions and conditions; previous 3.8-bit model; re-measurement pending) | Original BF16 | **Micrinf** |
|---|---|---|
| KMMLU-Pro (Korean expert knowledge, 500 questions) | 67.8 % | **66.0 %** |
| MMLU-Pro (English knowledge, 500 questions) | 81.2 % | **82.0 %** |
| IFEval (instruction following, strict / loose) | 79.0 / 81.7 % | **78.8 / 83.3 %** |
| CRUXEval-O (predicting code output, temperature 0) | 61.8 % | **63.3 %** |

- Same conditions: the engine's guards (system hints, script-switch penalty, repetition guard) off, Qwen's recommended sampling; the original BF16 with vLLM. Every row is within the margin of error of the original.
- Difference from the original (KL): Korean 0.039 · English 0.021 · code 0.011. No Chinese characters or kana in 45 questions, including ones that invite them (previous 3.8-bit model; re-measurement pending).
- Longer contexts need more memory (estimates): 512K needs 36 GB, 1M 48 GB or more.

</details>

[Server & CLI](docs/server.md) · [Linux · NVIDIA](docs/cuda.md) · [API & connecting](docs/api.md) · [Build from source](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · Made by [guswns531](https://github.com/guswns531) · Model by the Qwen team · Developed with assistance from Claude (Anthropic)

Speculative decoding uses the DFlash 2 draft model by Inco AI (Apache-2.0; DFlash, arXiv 2602.06036). Tree verification follows published work on token trees (SpecInfer, EAGLE-2, DDTree).
