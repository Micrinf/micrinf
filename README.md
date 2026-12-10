<a id="top"></a>
<p align="center"><img src="assets/logo.png" alt="Micrinf" width="140"></p>

<h1 align="center">Micrinf</h1>

<p align="center">
  <b>클라우드 결제 없이, 내 Mac에서 바로 돌리는 35B AI</b><br>
  <sub>Apple M5 Mac (32 GB) 최적화 · 채팅부터 Claude Code·Zed 연결까지</sub>
</p>

<p align="center">
  <a href="https://github.com/Micrinf/micrinf/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Micrinf/micrinf?label=release"></a>
  <img alt="Platform" src="https://img.shields.io/badge/macOS%2026-Apple%20M5-black">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac"><img alt="Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-Qwen4--35B--A3B-yellow"></a>
</p>

<p align="center"><b>한국어</b> · <a href="#english">English</a></p>

---

### 왜 Micrinf인가요?

- **가볍고 빠름:** Rust + Metal로 만든 최소 기능 런타임 · Apple M5 Mac 32 GB에서 메모리 약 22 GB
  - 초당 약 50토큰(오래 쓰면 발열로 약 30~35) · 약 5초 만에 시작
- **한국어·영어·코드 최적화:** 이 기준으로 직접 계층형 양자화 · 언어 섞임 방지
  - KMMLU-Pro 68.4% / MMLU-Pro 81.0% (생각 끔(비추론) 기준, 원본 67.8 / 81.2)\*
- **긴 대화:** 기본 64K · 길어지면 자동 요약, 또는 재시작 없이 문맥 늘리기 (32 GB Mac 최대 약 240K)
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

**준비물:** Apple M5 이상 · 메모리 32 GB · macOS 26 · 여유 공간 약 42 GB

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

2. **모델 받기** — 앱을 열면 안내에 따라 모델을 내려받습니다 (약 42 GB, 한 번만).
3. **사용 시작** — 바로 채팅하거나, 앱의 **설정 › 다른 앱 연결**에서 Claude Code·Zed를 연결합니다.

<details>
<summary><b>설치·연결 팁 (처음 열 때 보안 경고 · Claude Code · 4비트 모델 · 터미널 명령)</b></summary>

- **앱이 열리지 않을 때:** Apple 서명이 없는 앱이라 경고가 뜨면 **시스템 설정 › 개인정보 보호 및 보안 › 그래도 열기**를 누릅니다. 빌드된 앱이라 Rust 설치는 필요 없습니다.
- **Claude Code:** 앱이 만들어 두는 설정 파일로 실행합니다. 문맥은 128K 이상이 필요합니다(앱이 이 Mac의 최대치를 추천합니다).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  첫 질문은 Claude Code의 시스템 프롬프트(약 20K 토큰)를 읽느라 20초 안팎이 걸리고, 이후에는 2–8초 안에 답합니다.
- **4비트 모델:** 앱의 **설정 › 모델**에서 원본에 조금 더 가까운 [4비트 모델](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac)(약 44 GB, 메모리 약 23.5 GB, 32 GB Mac에서 문맥 최대 약 144K)로 바꿀 수 있습니다.
- **터미널 명령 `micrinf`:** 채팅 `micrinf`, 한 번 묻기 `micrinf -p "질문"`, 서버 `micrinf start | stop`, 모델 받기 `micrinf download`. brew로 설치하면 바로 쓸 수 있고, dmg로 설치했다면 한 번 연결합니다: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

### 알아 둘 점

- **지원 범위:** 텍스트 전용(이미지 입력 없음)이며 한국어와 영어를 지원합니다.
- **생각 모드:** 기본은 빠른 생각 끔입니다. 어려운 질문은 생각 모드(앱 메뉴, 터미널은 `/effort high`)가 더 정확합니다.
- **한 번에 하나씩:** 요청은 순서대로 처리합니다. 앱·Zed·Claude Code가 동시에 보내면 기다리며, 최근 대화 4개는 기억해 두어 오가도 다시 읽지 않습니다.
- **만든 방식:** Rust와 Apple Metal로 개인 사용자에게 꼭 필요한 기능만 담아 직접 만들었습니다. 한국어·영어·코드 기준으로 중요도에 따라 계층형 양자화(expert 평균 약 3.8비트, 나머지 층 INT8)를 하고, 필요한 부분만 메모리에 두고 나머지는 SSD에서 읽어 적은 메모리로 원본에 가까운 품질을 냅니다. 반복과 언어 혼용을 막는 장치도 넣었습니다.

<details>
<summary><b>성능과 상세 정보</b></summary>

M5 MacBook Air 32 GB 기준: 답변 약 50 tok/s (오래 쓰면 발열로 약 30~35), 읽기 약 1,100 tok/s, 시작 4–8초.

| 정확도 (생각 끔, 같은 문항) | 원본 BF16 | **Micrinf** |
|---|---|---|
| KMMLU-Pro (한국어 전문 지식) | 67.8 % | **68.4 %** |
| MMLU-Pro (영어 지식) | 81.2 % | **81.0 %** |
| IFEval (지시 따르기) | 79.0 % | **77.6 %** |

| CRUXEval-O (코드 실행 결과 예측, 800문항, temp 0, 생각 끔) | 원본 BF16 | **Micrinf** |
|---|---|---|
| 답 최대 128토큰 | 61.75 % | **60.75 %** |
| 답 최대 256토큰 | — | **66.75 %** |

- CRUXEval-O는 지금 모델로 측정했습니다(공식 프롬프트, 엔진 기본값 켬, 원본 BF16은 vLLM). Micrinf는 답 전에 풀이를 쓰는 경우가 많아 128토큰에서 잘리는 답이 84개(원본 4개)이고, 256토큰이면 대부분 끝까지 답합니다.
- \* KMMLU-Pro·MMLU-Pro·IFEval은 같은 모델의 이전 빌드(expert 모두 4비트 이상)에서 측정했습니다. 지금 모델과 원본의 차이(KL)는 한국어 0.048 · 영어 0.029 · 코드 0.012입니다.
- 더 긴 문맥은 메모리가 큰 Mac에서 가능합니다(추정): 256K는 36 GB, 512K는 48 GB, 1M은 64 GB 이상.

</details>

**Linux · NVIDIA (Jetson Thor, RTX)에서도 실행됩니다:** [docs/cuda.md](docs/cuda.md)

[서버·CLI](docs/server.md) · [API·연결](docs/api.md) · [소스에서 빌드](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · 만든 사람: [guswns531](https://github.com/guswns531) · 모델: Qwen 팀 · Claude (Anthropic)의 도움을 받아 개발

---

<a id="english"></a>
<p align="center"><a href="#top">한국어</a> · <b>English</b></p>

### Why Micrinf?

- **Light and fast:** a minimal Rust + Metal runtime · about 22 GB of memory on a 32 GB Apple M5 Mac
  - about 50 tokens/s (about 30–35 in long sessions, due to heat) · starts in about 5 s
- **Tuned for Korean, English and code:** our own tiered quantization on that basis · no language mixing
  - KMMLU-Pro 68.4% / MMLU-Pro 81.0% (thinking off; original 67.8 / 81.2)\*
- **Long chats:** 64K by default · summarized when long, or grow the context without a restart (up to about 240K on 32 GB)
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

**You need:** Apple M5 or later · 32 GB of memory · macOS 26 · about 42 GB of free disk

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

2. **Get the model** — open the app and follow the prompt to download it (about 42 GB, once).
3. **Start** — chat right away, or connect Claude Code and Zed in the app's **Settings › Connect other apps**.

<details>
<summary><b>Tips (first-launch warning · Claude Code · 4-bit model · terminal command)</b></summary>

- **If the app won't open:** it is not signed by Apple; open **System Settings › Privacy & Security › Open Anyway**. It is prebuilt, so no Rust is needed.
- **Claude Code:** run it with the settings file the app keeps. It needs a context of 128K or more (the app recommends this Mac's maximum).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  The first question takes about 20 s while Claude Code's system prompt (about 20K tokens) is read; later ones start in 2–8 s.
- **4-bit model:** in the app's **Settings › Model**, switch to the [4-bit model](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac) (about 44 GB, about 23.5 GB of memory, up to about 144K context on a 32 GB Mac), slightly closer to the original.
- **The `micrinf` terminal command:** chat `micrinf`, ask once `micrinf -p "question"`, server `micrinf start | stop`, get the model `micrinf download`. Ready after a brew install; after a dmg install, link it once: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

### Good to know

- **Scope:** text only (no image input); Korean and English.
- **Thinking mode:** the default is fast, with thinking off. Hard questions are more accurate with thinking on (the app menu, or `/effort high` in the terminal).
- **One at a time:** requests run in order; if the app, Zed and Claude Code send at once, they wait. The last 4 conversations are kept, so switching between them does not re-read them from the start.
- **How it is made:** written in Rust and Apple Metal with only the essentials a personal user needs. Tiered quantization by importance for Korean, English and code (about 3.8 bits per expert weight on average; the other layers INT8), with only what is needed in memory and the rest read from the SSD, gives quality close to the original in little memory. Guards against repetition and language mixing are built in.

<details>
<summary><b>Performance and details</b></summary>

On an M5 MacBook Air, 32 GB: answers about 50 tok/s (about 30–35 in long sessions, due to heat), reading about 1,100 tok/s, start-up 4–8 s.

| Accuracy (thinking off, same questions) | Original BF16 | **Micrinf** |
|---|---|---|
| KMMLU-Pro (Korean expert knowledge) | 67.8 % | **68.4 %** |
| MMLU-Pro (English knowledge) | 81.2 % | **81.0 %** |
| IFEval (instruction following) | 79.0 % | **77.6 %** |

| CRUXEval-O (predicting code output, 800 problems, temperature 0, thinking off) | Original BF16 | **Micrinf** |
|---|---|---|
| Answers up to 128 tokens | 61.75 % | **60.75 %** |
| Answers up to 256 tokens | — | **66.75 %** |

- CRUXEval-O was measured on the current model (official prompt, engine defaults on; the original BF16 with vLLM). Micrinf often works through the code before answering, so 84 answers hit the 128-token limit (the original: 4); with 256 tokens most finish.
- \* KMMLU-Pro, MMLU-Pro and IFEval were measured on an earlier build of the same model with all experts at 4 bits or more. The current model differs from the original (KL) by 0.048 for Korean, 0.029 for English and 0.012 for code.
- Longer contexts need more memory (estimates): 256K needs 36 GB, 512K 48 GB, 1M 64 GB or more.

</details>

**Also runs on Linux · NVIDIA (Jetson Thor, RTX):** [docs/cuda.md](docs/cuda.md)

[Server & CLI](docs/server.md) · [API & connecting](docs/api.md) · [Build from source](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · Made by [guswns531](https://github.com/guswns531) · Model by the Qwen team · Developed with assistance from Claude (Anthropic)
