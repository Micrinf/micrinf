<a id="top"></a>
<p align="center"><img src="assets/logo.png" alt="Micrinf" width="120"></p>

<h1 align="center">Micrinf</h1>

<p align="center"><strong>내 컴퓨터에서 가볍고 빠르게 돌아가는 AI 추론 엔진.</strong><br>
<span lang="en">A lightweight, high-performance inference engine for local AI.</span></p>

<p align="center">채팅 · 선택하고 질문하기 · 캡처하고 질문하기 · 문서 OCR · 문서 기반 질의응답 &nbsp; · &nbsp; <strong>모두 내 Mac에서 처리</strong><br>
<span lang="en">Chat · Select &amp; Ask · Capture &amp; Ask · Document OCR · Document Q&amp;A &nbsp; · &nbsp; <strong>All on your Mac</strong></span></p>

<p align="center">Qwen4-35B-A3B · Muse Glimmer 1.5 30B · PaddleOCR-VL 1.8<br>
<sub>Apple M5 이상 · 통합 메모리 24 GB 이상 권장</sub></p>

<p align="center">
  <a href="https://github.com/Micrinf/micrinf/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Micrinf/micrinf?label=release"></a>
  <img alt="macOS 26 · Apple M5+" src="https://img.shields.io/badge/macOS%2026-Apple%20M5%2B-black">
  <img alt="Linux CUDA" src="https://img.shields.io/badge/Linux-CUDA-76B900">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac"><img alt="Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-Qwen4--35B--A3B-yellow"></a>
</p>

<p align="center"><b>한국어</b> · <a href="README.md" lang="en">English</a></p>

<p align="center"><a href="#mac"><b>Mac에 설치</b></a> · <a href="#linux"><b>Linux에 설치</b></a> · <a href="docs/api.md">API</a> · <a href="#mac-speeds-ko">Mac 성능</a> · <a href="#rtx-3080-speeds-ko">CUDA 성능</a></p>

<p align="center"><strong>Qwen4-35B-A3B · 74.7 tok/s</strong> &nbsp; · &nbsp; <strong>Muse Glimmer 30B · 41.0 tok/s</strong><br>
<sub>32 GB M5 MacBook Air에서 Python 코드 생성 · Qwen4 3.8비트(생각 끔) · Muse 2.8비트(생각 끔) · <a href="#mac-speeds-ko">한국어·영어 성능과 측정 조건</a></sub></p>

## Mac 앱으로 논문 읽기

*Attention Is All You Need*.pdf의 그림 1과 표 2를 Micrinf에 물어봤습니다.

<table>
<tr>
<td width="50%" align="center" valign="top"><b>선택하고 질문하기</b><br><img src="assets/demos/select.gif" alt="선택하고 질문하기"><br><sub>글을 선택하고 <kbd>⌥⇧Space</kbd>를 누르세요.</sub></td>
<td width="50%" align="center" valign="top"><b>캡처하고 질문하기</b><br><img src="assets/demos/capture.gif" alt="캡처하고 질문하기"><br><sub><kbd>⌥⇧4</kbd>를 누르고 궁금한 그림을 드래그하세요.</sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><b>문서 OCR</b><br><img src="assets/demos/ocr.gif" alt="문서 OCR"><br><sub>PDF 원본과 추출한 그림·표를 나란히 비교하세요.</sub></td>
<td width="50%" align="center" valign="top"><b>문서에 질문하기</b><br><img src="assets/demos/documents.gif" alt="문서에 질문하기"><br><sub>실험 결과를 물어보고 출처를 눌러 원문을 확인하세요.</sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><b>일반 채팅</b><br><img src="assets/demos/chat.gif" alt="일반 채팅"><br><sub>Transformer를 두 문장으로 설명해 달라고 해 보세요.</sub></td>
<td width="50%" align="center" valign="top"><b>실행 상태</b><br><img src="assets/demos/status.gif" alt="실행 상태"><br><sub>메뉴 막대에서 모델과 메모리 사용량을 확인하세요.</sub></td>
</tr>
</table>

<sub>편집한 시연 영상입니다. 채팅에는 Qwen4-35B-A3B 3.8비트 모델과 Low 설정을 사용했고, 일부 마우스 움직임과 메뉴 조작은 재현했습니다.</sub>

## 시작하기

### Mac

**Apple M5 이상 · macOS 26 · 통합 메모리 24 GB 이상 권장**

Mac의 메모리에 맞춰 Qwen4 모델을 고르세요.

| 통합 메모리 | 권장 Qwen4 모델 | 디스크 여유 공간 |
|---|---|---|
| 24 GB | 2.5비트 | 약 39 GB |
| 32 GB | 3.8비트(기본) | 약 46 GB |
| 48 GB 이상 | 원본에 더 가까운 5.2비트 | 약 52 GB |

v0.4.0부터는 메모리가 더 적어도 작은 모델이 들어가면 실행할 수 있습니다. 24 GB 권장 사양은 앱의 모델 선택 기준을 따릅니다. 실측에는 32 GB Mac을 사용했고, 32 GB 미만인 Mac에서는 아직 시험하지 않았습니다.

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

2. **모델 받기** — Qwen4는 1.9비트(24.6 GB), 2.5비트(38.7 GB), 3.8비트(기본, 45.7 GB), 5.2비트(51.4 GB) 중 하나를 골라 **다운로드**를 누릅니다. Muse Glimmer 1.5 30B는 2.5비트(12.3 GB), 2.8비트(기본, 13.1 GB), 3.1비트(14.1 GB) 중에서 고르세요. [모델별 속도 비교](#mac-speeds-ko)
3. **사용 시작** — 바로 채팅하거나, 앱의 **설정 › 다른 앱 연결**에서 Claude Code·Zed를 연결합니다.

> Apple Silicon M4 이하 지원은 곧 추가할 예정입니다.

<a id="linux"></a>

### Linux · NVIDIA (RTX 30xx 이상)

**준비물:** RTX 30xx 이상(VRAM 10 GB 이상) · RAM 32 GB · x86_64(AVX2) · NVIDIA 드라이버 525 이상 · 여유 공간 약 34–50 GB(모델에 따라, 기본 3.8-bit는 약 44 GB)

- **Docker 서버 (권장)** — 서버만 컨테이너에서 실행합니다(이미지 약 1 GB, NVIDIA Container Toolkit 필요). 호스트의 `micrinf`가 컨테이너를 켜고 끄며, 로컬 설치와 같은 모델 폴더를 씁니다.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
  ```
- **로컬 설치** — `micrinf` 명령과 서버를 `~/.micrinf`에 직접 설치하고 모델을 받습니다(root 필요 없음). 채팅은 `micrinf`, 서버는 `micrinf start`.
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
  ```
- **Muse Glimmer 1.5 30B**도 Linux에서 실행됩니다. 2.5비트판은 초안 모델과 함께 10 GB GPU에 들어갑니다. `micrinf download --repo Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda`로 받거나 처음 실행할 때 고르세요.
- 자세한 내용: [docs/cuda.md](docs/cuda.md) · [RTX 3080 속도 비교](#rtx-3080-speeds-ko)

<a id="모델-고르기"></a>

## 지원 모델

| 채팅 모델 | 실행 환경 | 입력 | 양자화 | 기본 문맥 |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) | Apple M5 이상 · Metal | 글, 이미지 | 1.9, 2.5, **3.8**(기본), 5.2비트 | 64K |
| [Qwen4-35B-A3B](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) | Linux · NVIDIA RTX (CUDA) | 글 | 1.9, 2.5, **3.8**(기본), 5.2비트 | 128K |
| [Muse Glimmer 1.5 30B](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) | Apple M5 이상 · Metal | 글, 이미지 | 2.5, **2.8**(기본), 3.1비트 | 256K |
| [Muse Glimmer 1.5 30B](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda) | Linux · NVIDIA RTX (CUDA) | 글 | **2.5**(기본), 2.8, 3.1비트 | GPU에 맞는 만큼(10 GB에서 32K) |

**Mac 문서 OCR**에는 [PaddleOCR-VL 1.8과 PP-DocLayoutV4](https://huggingface.co/Micrinf/PaddleOCR-VL-1.8-Mac)를 씁니다. **설정 › 모델**에서 두 모델을 한 번에 내려받을 수 있습니다(약 1.2 GB).

**Qwen4-35B-A3B**의 기본 3.8비트 모델은 32 GB M5 MacBook Air에서 약 5초 만에 불러옵니다. Mac에서는 앱과 코딩 에이전트가 동시에 보낸 요청을 최대 4개까지 처리하고, 프롬프트 앞부분이 같으면 캐시를 공유합니다. 문맥은 기본 64K 토큰이며 메모리가 충분하면 400K까지, 실험용 SSD 모드에서는 1M까지 늘릴 수 있습니다.

여러 언어를 쓴다면 전체 어휘를 지원하는 `global` 모드를 선택하세요. 한국어 버전은 중국어·일본어 등 다른 언어의 출력 토큰을 제한해 한국어·영어·코드에 집중합니다. 채팅 중에 언어가 바뀌거나 같은 구절이 반복되는 현상을 줄이고, 반복이 계속되면 생성을 멈추거나 한 번 더 시도합니다.

**[Muse Glimmer 1.5 30B](docs/server.md#muse-glimmer)**는 Mac과 NVIDIA GPU에서 쓸 수 있습니다. Meta의 Dense 모델을 세 가지 판으로 제공합니다. **2.8비트**가 기본이고, **2.5비트**는 가장 작고 빠르며, **3.1비트**는 원본에 가장 가깝습니다([품질](#muse-quality)). DFlash 2 초안 모델을 포함해 다운로드 크기는 Mac 12.3–14.1 GB(Linux CUDA 11.3–13.1 GB)이며, 이미지 처리 모델(약 1 GB)은 따로 받습니다. Mac에서는 요청을 최대 4개까지 동시에 처리하며(작성 중인 답변들이 한 번의 계산을 함께 씁니다) 이미지 입력을 지원합니다. 문맥은 기본 256K, 최대 1M 토큰이고 생각 강도는 low부터 xhigh까지입니다. [PR #44](https://github.com/Micrinf/micrinf/pull/44)에서 상한을 늘렸으며 256K를 넘는 문맥은 아직 실제 모델로 시험하지 않았습니다. Linux에서는 한 번에 한 요청을 처리하며 글만 입력할 수 있습니다. **설정 › 모델**에서 고르거나 `micrinf download`를 실행하세요.

## Mac 앱과 개발 도구

- **모델과 생성 설정.** 앱에서 Qwen4 1.9·2.5·3.8·5.2비트 모델이나 Muse Glimmer 2.5·2.8·3.1비트 모델을 고르고 다운로드합니다. 중단된 다운로드는 검증된 지점부터 이어집니다. 문맥 길이, 언어 모드, 생각 수준, 그리디 생성도 앱에서 설정합니다.
- **실행 상태.** [대화 화면](assets/screenshots/chat.png)에서 프롬프트 처리 속도, 캐시된 토큰, 생성 속도를 봅니다. [메뉴 막대](assets/screenshots/menubar.png)에서는 서버 상태와 진행 중인 요청을 확인합니다. 기본 설정에서는 10분간 요청이 없으면 메모리 잠금을 풀고, 새 요청이 들어오면 다시 실행합니다.
- **선택하고 질문하기.** 어느 앱에서든 글을 선택하고 ⌥⇧Space를 누르면 번역, 추가 설명, 재작성을 요청하거나 직접 질문할 수 있습니다. 같은 대화에서 질문을 이어가려면 Shift+Enter를 누르세요. 선택한 글을 읽으려면 손쉬운 사용 권한이 필요합니다.
- **캡처하고 질문하기.** ⌥⇧4를 누르고 화면 영역을 끌어 고른 뒤 번역, 설명, 글자 추출을 하거나 직접 질문합니다. 찍은 그림은 복사하거나 저장하고, 대화는 채팅으로 이어갈 수 있습니다. 단축키와 버튼은 설정에서 바꿉니다. 처음 캡처할 때 macOS가 화면 기록 권한을 묻고, 허용한 뒤에는 앱을 다시 열어야 합니다.
- **문서 읽기 (OCR, Mac, v0.5.0부터).** 문서 패널(⌘D)에 PDF, PNG, JPEG를 끌어다 놓거나 `micrinf ocr file.pdf`를 실행하면 글, 표, 수식, 그림을 Markdown으로 바꿉니다. 앱에서 원본 페이지와 결과를 나란히 봅니다. Markdown 파일은 변환하지 않고 그대로 보관합니다. 문서를 켜 두면 채팅이 그 문서를 검색하고 읽어, 어느 문서의 몇 쪽인지 밝히며 답합니다. 모델은 따로 내려받습니다. 설정 › 모델에서 받거나 `micrinf download --repo Micrinf/PaddleOCR-VL-1.8-Mac`을 실행하세요. 저장 형식은 [OCR 문서](docs/ocr-documents.md)에 있습니다.
- **도구 연결.** 앱 설정에서 Claude Code와 Zed를 연결합니다. 다른 클라이언트는 [OpenAI 및 Anthropic 호환 API](docs/api.md)를 쓸 수 있습니다.

<table>
<tr>
<td width="50%" align="center"><img src="assets/screenshots/claude-code.png" alt="Claude Code"><br><sub><b>Claude Code</b><br>API 비용 없이 로컬 코딩</sub></td>
<td width="50%" align="center"><img src="assets/screenshots/zed.png" alt="Zed"><br><sub><b>Zed</b><br>에디터의 로컬 에이전트</sub></td>
</tr>
</table>

## 개인정보 보호

모델을 내려받으면 인터넷 연결 없이 Mac에서 채팅, 선택한 글 번역, 화면 분석, OCR, 문서 검색을 할 수 있습니다. Micrinf는 기본적으로 Hugging Face에서 모델을 내려받고 하루 한 번 GitHub에서 새 버전을 확인합니다. 새 버전 확인은 **설정 › 업데이트**에서 끌 수 있습니다. 터미널에서는 `MICRINF_NO_UPDATE_CHECK=1`을 설정하세요.

<a id="mac-speeds-ko"></a>

## Mac 성능

Rust로 만든 Micrinf 런타임은 모델 가중치를 제외하면 7~38 MB입니다. Apple M5 이상에서는 Metal 커널과 DFlash 2 트리 검증을 사용합니다. 두 모델 모두 32 GB M5 MacBook Air에서 측정했습니다.

### Qwen4-35B-A3B

기본 모델은 **3.8비트**입니다. 2.5비트와 5.2비트는 v0.3.1부터, 1.9비트는 v0.3.3부터 선택할 수 있습니다. 아래 수치는 메모리 32GB인 M5 MacBook Air에서 요청 하나를 처리할 때의 속도입니다. 단위는 초당 토큰입니다.

![Mac에서 Micrinf가 생성하는 초당 토큰 수와 모델별 GPU 메모리 사용량](assets/micrinf-speed-history.png)

그래프의 GPU 메모리 사용량은 8K 문맥에서 기록된 엔진 GPU 버퍼와 DFlash 2 할당량을 더한 값입니다.

| 모델 | 입력 2K | 입력 20K | 한국어 생성 | 영어 생성 | 코드 생성 |
|:--|--:|--:|--:|--:|--:|
| [2.5비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac) | 1,250 | 1,003 | **65.8** | **69.4** | **92.5** |
| **[3.8비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) · 기본** | 1,260 | 1,071 | 64.3 | 67.6 | 74.7 |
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

### Muse Glimmer 1.5 30B

기본 모델은 **2.8비트**입니다. 아래 수치는 32 GB M5 MacBook Air에서 요청 하나를 처리할 때의 초당 토큰 수입니다.

| 모델 | 입력 2K | 입력 20K | 한국어 생성 | 영어 생성 | 코드 생성 | 4개 동시 |
|:--|--:|--:|--:|--:|--:|--:|
| **[2.8비트](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) · 기본** | 319 | 339 | 26.3 | 36.9 | **41.0** | 43.9 |

[속도 테스트](tools/test/speed.py)의 한국어·영어 해시맵 설명과 Python 날짜 파서 작성 과제에서 DFlash 2와 그리디 방식으로, 추론 없이 각각 512토큰을 생성했습니다. "4개 동시"는 함께 작성한 답변 4개의 속도 합계입니다. 입력은 클라이언트에서 잰 프롬프트 처리 속도입니다.

2.5비트판은 계산 한 번에 걸리는 시간이 2.8비트판보다 약 5 % 짧고, 3.1비트판은 약 5 % 깁니다. 세 판 모두 0.6판보다 계산 한 번이 빠릅니다(9–18 %).

<details>
<summary>이전 측정 (0.6판)</summary>

| 모델 | 입력 2K | 입력 20K | 한국어 생성 | 영어 생성 | 코드 생성 |
|:--|--:|--:|--:|--:|--:|
| 2.5비트 (0.6) | 419 | 375 | 19.8 | 28.6 | 39.9 |

[PR #43](https://github.com/Micrinf/micrinf/pull/43)에서 같은 과제로 Mac이 식은 상태로 측정한 초당 토큰 수입니다. 그리디 방식으로 각각 512토큰을 생성했고 생각 강도는 **Low**였으므로 답변에 추론이 들어 있어 위 표와 직접 비교할 수 없습니다.

</details>

별도로 같은 클라이언트에서 생각 강도를 Low로 맞춰 128토큰씩 생성했습니다. 이때 Micrinf의 생성 속도는 Meta의 ExecuTorch `metal-int4-text` 모델을 실행한 Muse Inference 0.1.0rc6의 **1.2~2.1배**였습니다. [비교 조건 보기](https://github.com/Micrinf/micrinf/pull/43)

<a id="rtx-3080-speeds-ko"></a>

## RTX 3080 성능

**VRAM·RAM 계층형 오프로딩.** CUDA 엔진은 밀집 가중치와 KV 캐시를 VRAM에 두고, 자주 쓰이는 expert에 GPU 캐시를 우선 배정합니다. expert 가중치는 시스템 RAM에 보관하며, GPU 캐시에 없는 expert는 GPU로 옮기거나 전송·연산 비용에 따라 CPU에서 처리합니다. RAM이 부족하면 가장 적게 쓰이는 expert는 SSD에서 필요할 때 읽습니다. [CUDA 오프로딩 구현](crates/engine/cuda/src/offload/offload.rs)

Docker 이미지 크기는 Micrinf가 약 1 GB, vLLM이 약 38 GB입니다.

기본 모델은 **3.8비트**입니다. 아래 수치는 RTX 3080(10 GB)과 RAM 32 GB(x86_64, AVX2) 장비에서 요청 하나를 MTP 없이 처리할 때의 속도입니다. 단위는 초당 토큰입니다.

| 모델 | 입력 2K | 입력 8K | 한국어 생성 | 영어 생성 | 코드 생성 |
|:--|--:|--:|--:|--:|--:|
| [1.9비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Cuda)¹ | 1,899 | 2,226 | **129.6** | **132.3** | **129.3** |
| [2.5비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda) | 1,792 | 2,127 | 120.0 | 117.3 | 114.1 |
| **[3.8비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) · 기본** | 1,388 | 1,844 | 93.4 | 83.8 | 81.0 |
| [5.2비트](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Cuda)² | 1,122 | 1,614 | 78.5 | 66.1 | 64.7 |

입력은 프롬프트를 읽는 속도(프롬프트 토큰 수 ÷ 요청부터 첫 토큰까지의 시간), 생성은 첫 토큰 이후 답변을 쓰는 속도입니다. 생각을 끄고 그리디로 512토큰씩 생성했습니다. 기본 설정 그대로 측정했습니다(시작할 때 CPU 보정 포함).

¹ 가장 작은 모델(디스크 34 GB)로 가장 빠르지만 품질이 가장 많이 낮아집니다(KLD-11 `global` 0.3540, 1위 일치율 80.0 %, [양자화 품질](#quantization-quality) 참고).

² 5.2비트는 RAM이 32 GB보다 큰 장비를 권장합니다. 저장소(22 GB)가 측정 장비 32 GB의 대부분을 차지해 실행 중 여유가 약 5 GB뿐이었고, 서버가 스스로 MTP를 꺼서 MTP 표에는 수치가 없습니다.

<details>
<summary>MTP 속도 · 측정 방법</summary>

| 모델 | 생성 방식 | 한국어 | 영어 | 코드 |
|:--|:--|--:|--:|--:|
| 1.9비트 | MTP 그리디 | 153.6 | 149.5 | 157.6 |
| 2.5비트 | MTP 그리디 | 136.1 | 133.3 | 134.4 |
| 3.8비트 | MTP 그리디 | 98.5 | 84.9 | 84.4 |
| 5.2비트 | MTP 그리디 | – | – | – |

- 입력은 이 저장소의 문서와 소스로 만든 2,048토큰과 8,192토큰 프롬프트를 요청부터 첫 토큰까지(토큰 1개 답, 클라이언트 시계)로 따로 측정했습니다. 서버가 보고하는 `prefill_tok_s`는 긴 프롬프트에서 시간 일부를 빼므로 쓰지 않았습니다. 생성은 한국어와 영어로 해시맵을 설명하고 Python 날짜 파서를 작성하는 세 가지 과제로 측정했습니다(Mac 수치와 같은 과제).
- 각 수치는 3회(5.2비트는 RAM이 빠듯해 5회) 측정의 중앙값이며, 실행마다 서버를 새로 시작했습니다. 방법은 `tools/test/speed.py`를 따릅니다.
- MTP는 한 번에 토큰 1개를 초안으로 씁니다(기본값). 문맥은 이 GPU의 기본값(128K, 저장소가 작은 1.9비트는 256K), 방식은 Offload(expert 일부는 VRAM, 나머지는 RAM)입니다.

</details>

### RTX 3080에서 Muse Glimmer 1.5 30B

Linux 기본인 2.5비트판은 DFlash 2 초안 모델, 약 32K 문맥과 함께 RTX 3080의 10 GB에 들어갑니다.

| 모델 | 입력 2K | 입력 20K | 한국어 생성 | 영어 생성 | 코드 생성 |
|:--|--:|--:|--:|--:|--:|
| **[2.5비트](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda) · 기본** | 1,614 | 1,476 | 112.6 | 149.2 | **200.5** |

24K 문맥에서 위와 같은 과제로 DFlash 2와 그리디 방식으로 512토큰씩 생성했습니다. 샘플링(temperature 1.0, top-p 0.95, top-k 64)에서는 초당 106 / 142 / 170토큰입니다. 최대 VRAM 사용량은 9,815 MiB였습니다.

<a id="quantization-quality"></a>

### 양자화 품질 · Micrinf 자체 평가

Micrinf는 expert 텐서마다 양자화 오차를 측정해 비트 폭을 다르게 배정합니다.

KLD-11은 11개 영역의 문서 382개에서 전체 어휘를 사용해 vLLM BF16의 다음 토큰 분포와 비교합니다. 표에는 각 Micrinf Mac 모델과 본체 가중치 크기가 가장 가까운 GGUF를 나란히 놓았습니다.

![14개 비교 모델의 가중치 크기와 KLD](assets/micrinf-kld-size-ko.png)

| 모델 | 본체 가중치¹ | KLD-11 `global` ↓ | 1위 일치율 ↑ | KMMLU-Pro ↑ | MMLU-Pro ↑ |
|:--|--:|--:|--:|--:|--:|
| vLLM BF16 | — | — | — | 339/500 (67.8%) | 406/500 (81.2%) |
| **[1.9bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Mac)** | **9.8 GB** | **0.3421** | **79.8%** | — | — |
| [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ1_S) | 9.8 GB | 0.4079 | 77.8% | — | — |
| **[2.5bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac)** | **12.6 GB** | **0.1991** | **85.1%** | 64.8% | 81.4% |
| [ISTA GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#available-files) | 12.90 GB | 0.2837 | 81.5% | — | — |
| **[3.8bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac)** | **20.2 GB** | **0.0915** | **90.8%** | 65.8% | 81.8% |
| [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) | 20.5 GB | 0.0978 | 89.9% | — | — |
| **[5.2bit-Mac](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac)** | **25.8 GB** | **0.0653** | **92.5%** | 68.6% | 81.0% |
| [Unsloth UD-Q5_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q5_K_S) | 25.9 GB | 0.0742 | 91.6% | — | — |

1위 일치율은 가장 높은 확률의 다음 토큰이 BF16 기준과 같은 비율입니다.

¹ n-gram을 제외한 모델 본체 가중치입니다. KLD와 1위 일치율의 14종 비교 및 크기 산정 기준은 [KLD-11 전체 결과](docs/kld-11.md)를 참고하세요.

vLLM BF16은 기존 평가의 기준 점수입니다. Mac 3종과 과제별로 같은 500문항을 사용했습니다. 아래의 앱 설정은 Micrinf에 적용됩니다.

과제 점수는 Micrinf v0.3.1의 `korean` 모드에서 앱 기본 자동 샘플링과 보호 기능을 유지하고, 생각 끔·시드 미고정으로 과제별 500문항을 한 번 평가한 결과입니다. 2.5·3.8bit-Mac은 64K 문맥, 5.2bit-Mac은 평가 전용 36K 문맥과 256행 프리필 버퍼를 사용했습니다. 동일 조건의 과제 점수가 없는 모델은 대시로 표시했습니다.

<a id="muse-quality"></a>

#### Muse Glimmer 1.5 30B

같은 KLD-11 문서로 Muse Glimmer의 BF16 가중치와 비교했습니다(Mac 엔진에서 측정).

| 모델 | 층 가중치 | KLD-11 ↓ | 1위 일치율 ↑ |
|:--|--:|--:|--:|
| [2.5비트](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac) | 8.8 GB | 0.1084 | 87.6% |
| **[2.8비트](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac) · 기본** | **9.6 GB** | **0.0758** | **89.6%** |
| [3.1비트](https://huggingface.co/Micrinf/Muse-Glimmer-1.5-30B-Trellis-3.1bit-Mac) | 10.7 GB | 0.0516 | 91.3% |
| v0.6의 2.5비트(이전 판) | 8.7 GB | 0.1050 | — |

층 가중치는 52개 층과 출력 헤드입니다. CUDA판의 가중치도 같습니다.

## 플랫폼별

| | Mac (M5, 32 GB) | RTX 3080 (10 GB) |
|---|---|---|
| 설치 | 앱 (brew · dmg) | Docker 서버 · 로컬 설치 |
| 실행 방식 | 필요한 부분만 메모리, 나머지는 SSD | 자주 쓰는 expert는 VRAM 캐시, expert 저장소는 RAM |
| 답변 속도 (혼자) | 약 64~75 tok/s (DFlash 2) | 약 81~93 tok/s ([표](#rtx-3080-speeds-ko)) |
| 동시 요청 | 최대 4 | 2 |
| 최대 문맥 | 288K (SSD로 1M) | 128K |
| 메모리 | 약 22 GB (64K) | VRAM 10 GB · RAM 약 19 GB |

Linux에서도 동시 요청(우선순위), 공유 프롬프트, 디스크에 저장되는 대화를 씁니다. RTX 3080에서도 같은 내용으로 시작하는 요청은 그 부분을 함께 씁니다(같은 20K 프롬프트의 두 번째 요청이 0.75초 만에 시작). SSD 문맥(메모리 초과)은 Mac 전용입니다.

## 다른 실행 환경과 비교

| Mac (같은 M5 MacBook Air 32 GB) | llama.cpp + Unsloth UD-IQ4_XS | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac) |
|---|---|---|
| 답변 속도 | 33 tok/s (MTP 41) | **약 64~75 tok/s** (DFlash 2) |
| 첫 토큰 2K / 20K | 5.5초 / 60초 | **1.7초 / 19초** |
| 크기 (n-gram 제외, MTP 포함) | 20.5 GB | 20.6 GB |

| RTX 3080 10 GB + RAM 32 GB | [Strata](https://github.com/Niko1221/Strata) Compact | Strata Compact-v3 | Strata Balanced | [Micrinf 3.8bit](https://huggingface.co/Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda) |
|---|---|---|---|---|
| 크기 (n-gram·MTP 제외) | 11.5 GB | 15.3 GB | 22.6 GB | 20.0 GB |
| 답변 속도 | 73–79 tok/s | 34–49 tok/s | 20–22 tok/s | **87.3–98.1 tok/s**¹ |
| 첫 토큰 8K / 16K | 7.9초 / 15.8초 | 23.2초 / 45.0초 | 45.5초 / 89.1초 | **4.9초 / 9.3초** |
| 원본과의 차이 KL (한국어 / 영어 / 코드) | 0.92 / 0.34 / 0.15 | 0.31 / 0.24 / 0.068 | 0.098 / 0.032 / 0.018 | **0.057 / 0.029 / 0.012** |
| GSM8K (100문항) | 90 % | 89 % | 96 % | 95 % |
| KMMLU-Pro (100문항) | 60 % | 63 % | 67 % | 62 % |
| 한국어 답의 한자 (6개 질문) | 69자 | 34자 | 44자 | **0자** |

- 모두 RTX 3080에서 같은 프롬프트·같은 문항으로 MTP 없이, 생각 끔으로 측정했습니다. Strata는 v0.2.29의 기본 설정입니다. 100문항은 ±5 %p 정도의 오차가 있습니다.
- KL은 원본(BF16)과의 다음 토큰 분포 차이로, 낮을수록 원본에 가깝습니다(한국어·영어·코드 문서 12개, 같은 문서와 같은 기준).

¹ 12월 13일 Micrinf 단독 실측. 4K 문맥, MTP 끔, 영어·한국어·코드별 프롬프트 8개에서 각각 256토큰을 생성했습니다. 위 비교와 측정 조건이 다릅니다.

## 자세히 보기

<details>
<summary><b>설치·연결 팁 (처음 열 때 보안 경고 · Claude Code · 모델 · 터미널 명령)</b></summary>

- **앱이 열리지 않을 때:** Apple 서명이 없는 앱이라 경고가 뜨면 **시스템 설정 › 개인정보 보호 및 보안 › 그래도 열기**를 누릅니다. 빌드된 앱이라 Rust 설치는 필요 없습니다.
- **Claude Code:** 앱이 만들어 두는 설정 파일로 실행합니다. 문맥은 128K 이상이 필요합니다(앱이 이 Mac의 최대치를 추천합니다).
  ```sh
  claude --settings ~/.micrinf/claude-code.json
  ```
  첫 질문은 Claude Code의 시스템 프롬프트(약 20K 토큰)를 읽느라 20초 안팎이 걸리고, 이후에는 2–8초 안에 답합니다.
  셸 명령은 macOS 샌드박스 안에서 묻지 않고 실행됩니다(쓰기는 프로젝트 폴더 안, 네트워크는 패키지 저장소만). 프로젝트 편집은 자동 승인되고, 샌드박스 밖이 필요한 명령은 물어봅니다. auto mode와 웹 검색은 Claude 모델이 필요해서 쓰지 않습니다.
- **모델 선택** — Qwen4 네 모델 모두 `korean` 모드와 `global` 모드를 지원합니다. 1.9비트는 가장 작은 대신 품질이 가장 낮습니다. 5.2비트는 메모리 48 GB 이상을 권장합니다. 앱의 **설정 › 모델**이나 터미널의 `micrinf download --help`에서 확인하세요.
- **업데이트 알림:** 앱과 `micrinf`가 하루 한 번 api.github.com에 새 버전이 있는지 묻고(버전 정보만 보냄), 있으면 업그레이드 방법(`brew upgrade --cask micrinf`)을 알려 줍니다. 자동으로 받거나 설치하지 않습니다. 끄기: **설정 › 업데이트** 또는 `MICRINF_NO_UPDATE_CHECK=1`.
- **터미널 명령 `micrinf`:** 채팅 `micrinf`, 한 번 묻기 `micrinf -p "질문"`, 서버 `micrinf start | stop`, 모델 받기 `micrinf download`. brew로 설치하면 바로 쓸 수 있고, dmg로 설치했다면 한 번 연결합니다: `sudo mkdir -p /usr/local/bin && sudo ln -sf /Applications/Micrinf.app/Contents/MacOS/micrinf /usr/local/bin/`

</details>

<details>
<summary><b>알아 둘 점 (지원 범위 · 생각 모드 · 동시 요청 · 대화 저장 · SSD 모드 · 만든 방식)</b></summary>

- **지원 범위:** Qwen4는 한국어와 영어 텍스트를 지원합니다. Mac에서는 v0.4.0부터 이미지도 읽습니다. 앱에 끌어 놓거나 붙여넣거나 첨부하고, API로도 보낼 수 있습니다.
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

[서버·CLI](docs/server.md) · [Linux·NVIDIA](docs/cuda.md) · [API·연결](docs/api.md) · [소스에서 빌드](CONTRIBUTING.md) · Apache-2.0 ([NOTICE](NOTICE)) · 모델: Qwen 팀, Meta Superintelligence Labs · Claude (Anthropic)의 도움을 받아 개발

<p>추측 디코딩에는 Inco AI의 DFlash 2 드래프트 모델(Apache-2.0, DFlash, arXiv 2602.06036)을 사용합니다. 트리 검증은 SpecInfer, EAGLE-2, DDTree의 공개 연구를 따릅니다.</p>
