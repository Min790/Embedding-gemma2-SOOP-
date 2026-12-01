# Embedding-gemma2-SOOP- (초고속 한국어 VOD 타임라인 추출기)

Google **EmbeddingGemma-2** + **Notesoop-STT-Ko-v2** 기반 **NVIDIA CUDA 3-Stage 비동기 타임라인 분석기**입니다.

### 3줄 요약
1. **11시간 41분짜리 영상 받아쓰기를 4분(245초) 만에 끝내는 초고속 타임라인 추출기**입니다. (엔비디아 GPU 권장)
2. 초경량 모델 특성상 들리는 대로 받아적는 오타가 꽤 있지만, **생성된 `.txt` 대본을 그대로 제미나이(Gemini) 같은 AI에 넣고 "하이라이트 구간 찾아줘" 하면 꽤 잘 찾아줍니다.**
3. `run.bat` 실행 → 영상 링크(SOOP·치지직·씨미·유튜브) 입력 또는 로컬 영상 선택 → 기다리면 끝!

---

## 주요 기능

- **원클릭 자동 환경 구성 (`run.bat`):**
  - 별도 Python 설치 없이 `run.bat`만 실행하면 폴더 내부(`python/`)에 독립 포터블 Python 3.11 + CUDA PyTorch + 의존 패키지를 자동 구성하고 실행합니다.
  - Windows용 사전 빌드 **KenLM 5-gram (`kenlm.cp311-win_amd64.pyd`, 한글 경로 패치)** + **네이티브 C++17 Beam Search (`fast_beam_search_v3.dll`)**가 `prebuilt/`에 포함되어 컴파일러 없이 바로 활성화됩니다.
- **SOOP · 치지직 · 씨미 · YouTube 최저화질/오디오 우선 다운로드:**
  - 오디오 전용(`worstaudio`) 우선 다운로드 (`AppData/Local/Temp` 미사용).
  - **SOOP 장시간 분할 VOD (`part 1..N`) 자동 감지 & FFmpeg 무손실 오디오(`.m4a`) 연속 병합** 지원.
  - 로컬에서 분할 파트 파일 1개만 선택해도 같은 폴더의 형제 파트를 자동 감지해 한 번에 병합 분석 가능.
- **NVIDIA CUDA 3-Stage 비동기 파이프라인:**
  - **Stage 1 (CPU Producer):** FFmpeg 1시간(3,600초) 단위 스트리밍 PCM 추출 → Silero VAD(ONNX) 최대 20초 컷팅 → Length Bucketing (`pin_memory=True`)
  - **Stage 2 (CUDA Consumer):** 가용 VRAM 기반 자동 배치 사이즈(4~64) + `bfloat16` 추론 + **OOM 발생 시 자동 배치 1/2 축소 재시도**
  - **Stage 3 (CPU ProcessPool):** 멀티프로세싱 C++17 Beam Search + KenLM 5-gram + CTC 프레임 오프셋 단어 타임스탬프 추출 → `kiwipiepy` 문장 분리 → **1시간 단위 체크포인트(`.json`/`.srt`) 저장 (이어하기 지원)**
- **결과 내보내기:** `outputs/<제목>/`에 `.txt` / `.srt` / `.json` 자동 저장 + GUI에서 복사·수동 저장 지원.

---

## 사용 방법

1. 저장소 다운로드 (`git clone` 또는 ZIP 다운로드 후 압축 해제)
2. `run.bat` 더블 클릭 *(최초 1회 포터블 Python·PyTorch·모델 자동 다운로드 진행)*
3. 영상 링크 붙여넣기 또는 **로컬 파일 선택**
4. **타임라인 분석 시작** 클릭

> 파이프라인 구조도는 [pipeline_flowchart.html](pipeline_flowchart.html)을 브라우저로 열면 확인할 수 있습니다.

<img width="871" height="802" alt="image" src="https://github.com/user-attachments/assets/bd4e72c1-8d68-4195-8698-43d6b16f5cf7" />
<img width="3120" height="4425" alt="cuda_stt_pipeline_flowchart_3x (1)" src="https://github.com/user-attachments/assets/f327d51d-0728-499d-b745-e3fec2b1109b" />


---

## 시스템 요구사항

- **OS:** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA CUDA GPU (RTX 30/40 시리즈 권장, VRAM에 맞춰 배치 사이즈 자동 조절)

---

## 라이선스 및 출처

- STT 모델: [Phsoft-ai/Notesoop-STT-Ko-v2](https://huggingface.co/Phsoft-ai/Notesoop-STT-Ko-v2) (Apache 2.0)
- 오디오 백본: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0)
