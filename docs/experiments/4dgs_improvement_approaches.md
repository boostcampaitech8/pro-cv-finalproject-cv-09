# 4DGS 배경 제거 문제 해결 접근법

> 작성일: 2025-02-03
> 목적: 배경 제거된 단일 객체의 4DGS 학습 품질 개선을 위한 접근법 정리

---

## 1. 문제 요약

### 1.1 현재 상황
- **성공**: 배경 포함 학습 시 정상 작동 (1,080 → 223,689 포인트)
- **실패**: 배경 제거(BiRefNet) 시 학습 실패 (5,000 → 5,005 포인트)
- **원인**: Densification에 필요한 gradient 부족

### 1.2 근본 원인 분석

```
[배경 포함 시]
- 전체 픽셀에서 gradient 발생
- 모든 초기 포인트가 학습 신호 수신
- Densification 조건 충족 → 포인트 증가 → 고품질 렌더링

[배경 제거 시]
- 객체 영역(~10-20%)만 gradient 발생
- 대부분의 초기 포인트가 신호 없음
- Densification 미발생 → 포인트 정체 → 렌더링 실패
```

### 1.3 D-NeRF와의 차이점

| 항목 | D-NeRF (lego) | 우리 프로젝트 |
|-----|--------------|-------------|
| 카메라 이동 | 객체 주변 **360° 회전** | **단일 방향** 이동 |
| 시점 커버리지 | 다각도 (모든 방향) | 제한적 (한 방향) |
| 배경 | 투명 (RGBA) | 투명 또는 포함 |
| 결과 | 성공 (다각도로 충분한 gradient) | 실패 (단일 방향 + 배경 제거) |

**핵심 발견**: 논문 Section 5.5에서도 "the absence of background points cause the struggle of optimizing 4D Gaussians" 언급

---

## 2. 접근법 분류

### 카테고리 A: 현재 파이프라인 개선 (코드 수정)
### 카테고리 B: 다각도 뷰 생성 (새로운 데이터 파이프라인)

---

## 3. 카테고리 A: 현재 파이프라인 개선

### A1. 배경 포함 학습 → 렌더링 후 마스킹 ⭐ 권장

**난이도**: ⭐ (쉬움)
**예상 효과**: ✅ 높음 (이미 검증됨)

**원리**:
```
학습 단계: 배경 포함 전체 이미지로 4DGS 학습
렌더링 단계: BiRefNet으로 배경 제거 후처리
```

**장점**:
- 이미 `black_cat_with_bg` 실험에서 성공 확인
- 코드 수정 최소화
- 안정적인 학습

**단점**:
- 렌더링마다 BiRefNet 추론 필요 (추가 시간)
- 배경과 객체 경계가 완벽하지 않을 수 있음

**구현**:
```bash
# 1. 배경 포함 데이터 생성
python manage.py process-unity \
    inputs/black_cat/output_cat.mp4 \
    inputs/black_cat/full_data.json \
    inputs/black_cat/original.mp4 \
    --output black_cat_with_bg --frames 40 --resize 0.5
    # --remove-bg 제거!

# 2. 학습
python manage.py train data/black_cat_with_bg

# 3. 렌더링 후 BiRefNet으로 배경 제거 (별도 스크립트 필요)
```

---

### A2. 초기 포인트를 마스크 영역에만 생성

**난이도**: ⭐⭐ (중간)
**예상 효과**: ✅ 높음

**원리**:
```
[현재]
초기 포인트 5000개가 전체 bounding box에 랜덤 분포
→ 대부분이 배경 영역 → gradient 없음

[개선]
초기 포인트 5000개를 마스크(고양이) 영역에만 분포
→ 모든 포인트가 gradient 수신 → Densification 가능
```

**구현 방향**:
```python
# src/patches_4dgs/sfm_free.py 또는 관련 코드 수정

def init_points_in_mask(depth_map, alpha_mask, num_points=5000):
    """마스크 영역 내에서만 초기 포인트 생성"""
    # 1. alpha > 0.5인 픽셀 위치 추출
    foreground_pixels = np.where(alpha_mask > 0.5)

    # 2. 해당 위치의 깊이값으로 3D 포인트 생성
    points_3d = []
    for y, x in zip(*foreground_pixels):
        z = depth_map[y, x]
        point = unproject_pixel(x, y, z, camera_intrinsics)
        points_3d.append(point)

    # 3. num_points개 샘플링
    indices = np.random.choice(len(points_3d), num_points)
    return np.array(points_3d)[indices]
```

**장점**:
- 카메라 파라미터 변경 불필요
- 배경 제거 데이터와 호환
- 모든 초기 포인트가 유효

**단점**:
- 4DGS 초기화 코드 수정 필요
- MiDaS 깊이 추정 품질에 의존

---

### A3. 이미지 Crop (고양이 영역만 잘라내기)

**난이도**: ⭐⭐⭐ (어려움)
**예상 효과**: ⭕ 중간

**원리**:
```
[현재]                         [Crop 후]
800x600 이미지                  200x300 이미지
고양이가 10% 차지               고양이가 80%+ 차지
```

**구현 방향**:
```python
def crop_to_mask(image, alpha_mask, padding=20):
    """마스크 영역 + 패딩으로 이미지 크롭"""
    # 1. Bounding box 계산
    rows = np.any(alpha_mask > 0.5, axis=1)
    cols = np.any(alpha_mask > 0.5, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    # 2. 패딩 추가
    y_min = max(0, y_min - padding)
    y_max = min(image.shape[0], y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(image.shape[1], x_max + padding)

    # 3. 크롭
    cropped = image[y_min:y_max, x_min:x_max]

    # 4. 카메라 파라미터 재계산 필요!
    # principal point, FOV 조정

    return cropped, (x_min, y_min, x_max, y_max)
```

**주의사항**:
- ⚠️ 프레임마다 bounding box가 다름 (객체 이동)
- ⚠️ 카메라 intrinsics 재계산 필수
- ⚠️ 3D 공간 일관성 유지 어려움

**장점**:
- 유효 픽셀 비율 대폭 증가
- 메모리 효율적

**단점**:
- 구현 복잡도 높음
- 공간 정합성 문제 가능

---

### A4. bg_weight 더 높이기 (0.5)

**난이도**: ⭐ (쉬움)
**예상 효과**: ⭕ 중간

**현재 상태**:
```python
# src/patches_4dgs/alpha.py (이미 적용됨)
bg_weight = 0.1  # 배경에 10% 가중치
```

**시도할 수정**:
```python
bg_weight = 0.5  # 배경에 50% 가중치
```

**적용 방법**:
```bash
# 서버에서 직접 수정
sed -i 's/bg_weight = 0.1/bg_weight = 0.5/g' external/4dgs/train.py

# 또는 alpha.py 수정 후 재적용
python manage.py setup --model 4dgs
```

**장점**:
- 구현 매우 간단

**단점**:
- 이전 테스트에서 bg_weight=0.1로도 효과 미미
- 배경에 노이즈가 학습될 위험

---

## 4. 카테고리 B: 다각도 뷰 생성

### B1. SV4D 2.0 (Stable Video 4D) ⭐⭐⭐ 강력 추천

**소스**: `reference/generative-models/`
**논문**: https://arxiv.org/pdf/2503.16396

**입력/출력**:
```
입력: 단일 비디오 (12-21 프레임, 흰 배경 객체)
출력: 다각도 비디오 (12 프레임 × 4 뷰 = 48 프레임)
```

**파이프라인**:
```
Unity 비디오 → BiRefNet 배경 제거 → SV4D 2.0 → 다각도 비디오
                                              ↓
                                    기존 4DGS로 학습 (D-NeRF처럼)
```

**설치 및 실행**:
```bash
cd reference/generative-models

# 환경 설정
python3.10 -m venv .sv4d
source .sv4d/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements/pt2.txt
pip install .

# 모델 다운로드
huggingface-cli download stabilityai/sv4d2.0 sv4d2.safetensors --local-dir checkpoints

# 실행
python scripts/sampling/simple_video_sample_4d2.py \
    --input_path /path/to/cat_video.mp4 \
    --remove_bg=True \
    --output_folder outputs/sv4d_cat
```

**출력 형식**:
- 4개 각도에서 본 12프레임 비디오
- D-NeRF 형식과 유사하게 변환 필요

**장점**:
- 단일 비디오에서 다각도 자동 생성
- Stability AI의 검증된 모델
- 기존 Unity 데이터 활용 가능

**단점**:
- 별도 환경 설정 필요
- 출력을 4DGS 형식으로 변환 필요
- GPU 메모리 요구량 높음

---

### B2. SV4D (이전 버전)

**입력/출력**:
```
입력: 단일 비디오 (21 프레임)
출력: 40 프레임 (5 프레임 × 8 뷰)
```

**특징**:
- SV3D로 첫 프레임의 multi-view 먼저 생성
- 그 후 SV4D로 시간 확장

**실행**:
```bash
# 모델 다운로드
huggingface-cli download stabilityai/sv3d sv3d_u.safetensors --local-dir checkpoints
huggingface-cli download stabilityai/sv4d sv4d.safetensors --local-dir checkpoints

# 실행
python scripts/sampling/simple_video_sample_4d.py \
    --input_path /path/to/cat_video.mp4 \
    --remove_bg=True
```

---

### B3. STAG4D ⭐⭐⭐ 강력 추천 (4DGS 직접 출력!)

**소스**: `reference/STAG4D/`
**논문**: ECCV 2024

**핵심 특징**: **4DGS를 직접 출력!** (변환 불필요)

**입력/출력**:
```
입력: RGBA 이미지 시퀀스 (배경 제거된)
출력: 4D Gaussian Splatting 모델 (최종 결과물!)
```

**파이프라인**:
```
Unity 비디오 → BiRefNet → RGBA 이미지들 → STAG4D
                                           ↓
                         Zero123++로 다각도 생성 + 4DGS 학습
                                           ↓
                                    4DGS 모델 직접 출력!
```

**데이터 준비**:
```
dataset/
└── black_cat/
    ├── 0_rgba.png
    ├── 1_rgba.png
    ├── 2_rgba.png
    └── ...
```

**설치 및 실행**:
```bash
cd reference/STAG4D

# 의존성 설치
pip install -r requirements.txt
git clone --recursive https://github.com/slothfulxtx/diff-gaussian-rasterization.git
pip install ./diff-gaussian-rasterization
pip install ./simple-knn

# Zero123++ 모델 다운로드 필요 (guidance/zero123pp)

# 다각도 생성
python scripts/gen_mv.py --path dataset/black_cat --pipeline_path guidance/zero123pp

# 4DGS 학습 (GUI 포함)
python main.py --config configs/stag4d.yaml path=dataset/black_cat save_path=black_cat gui=True

# 시각화
python visualize.py --config configs/stag4d.yaml path=dataset/black_cat save_path=black_cat
```

**장점**:
- **4DGS 직접 출력** (추가 변환 불필요!)
- Zero123++로 자동 다각도 생성
- 배경 제거된 RGBA 데이터와 완벽 호환
- ECCV 2024 논문 검증

**단점**:
- Zero123++ 모델 설정 필요
- 별도 환경 구축

---

### B4. V3D (참고용)

**소스**: `reference/V3D/`

**입력/출력**:
```
입력: 단일 이미지
출력: 3D Gaussian Splatting (정적)
```

**용도**: 이미지 → 3D (정적 장면용)
**참고**: 동적 장면에는 부적합, 참고용으로만 활용

---

## 5. 권장 실행 순서

```
┌─────────────────────────────────────────────────────────────┐
│  Phase 1: 즉시 실행 가능 (검증된 방법)                        │
├─────────────────────────────────────────────────────────────┤
│  A1. 배경 포함 학습 → 렌더링 후 마스킹                        │
│      - 이미 black_cat_with_bg에서 성공                       │
│      - 바로 적용 가능                                        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Phase 2: 단기 개선 (1-2일)                                  │
├─────────────────────────────────────────────────────────────┤
│  A2. 초기 포인트 마스크 영역 생성                             │
│      - 코드 수정 필요                                        │
│      - 배경 제거 데이터에서 직접 학습 가능                    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Phase 3: 중기 개선 (3-5일) - 다각도 생성                     │
├─────────────────────────────────────────────────────────────┤
│  B3. STAG4D (권장)                                          │
│      - 4DGS 직접 출력                                        │
│      - 가장 완결적인 솔루션                                   │
│                                                             │
│  B1. SV4D 2.0 (대안)                                        │
│      - 다각도 데이터 생성                                    │
│      - 기존 4DGS 파이프라인 활용                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. 데이터 흐름 비교

### 현재 (실패)
```
Unity 비디오 ─→ BiRefNet ─→ 단일 뷰 (투명) ─→ 4DGS ─→ ❌ 실패
                              │
                              └─ gradient 부족, densification 미발생
```

### A1: 배경 포함 학습
```
Unity 비디오 ─→ 단일 뷰 (배경 포함) ─→ 4DGS ─→ ✅ 성공
                                                  │
                                                  ↓
                                    렌더링 ─→ BiRefNet ─→ 배경 제거 출력
```

### B1: SV4D
```
Unity 비디오 ─→ BiRefNet ─→ SV4D ─→ 다각도 비디오 (4-8 뷰)
                                           │
                                           ↓
                              D-NeRF 형식 변환 ─→ 4DGS ─→ ✅ 성공 기대
```

### B3: STAG4D (가장 간결)
```
Unity 비디오 ─→ BiRefNet ─→ RGBA 이미지들 ─→ STAG4D ─→ ✅ 4DGS 직접 출력!
                                              │
                                              └─ Zero123++로 내부 다각도 생성
```

---

## 7. Reference 폴더 구조

```
reference/
├── 4DGaussians/        # 원본 4DGS (D-NeRF lego 학습 성공)
├── generative-models/  # SV4D, SV3D, SVD (Stability AI)
├── STAG4D/             # 4DGS 직접 출력 (ECCV 2024)
├── V3D/                # Image-to-3D (참고용)
├── BiRefNet/           # 배경 제거
├── MiDaS/              # 깊이 추정
├── gaussian-splatting/ # 3DGS 원본
└── rerun/              # 시각화
```

---

## 8. 실험 체크리스트

### Phase 1 체크리스트
- [ ] A1: 배경 포함 학습 완료
- [ ] A1: 렌더링 후 BiRefNet 마스킹 스크립트 작성
- [ ] A1: 결과물 품질 확인

### Phase 2 체크리스트
- [ ] A2: 마스크 기반 초기 포인트 생성 코드 작성
- [ ] A2: sfm_free.py 또는 관련 패치 수정
- [ ] A2: 배경 제거 데이터로 학습 테스트

### Phase 3 체크리스트 (STAG4D)
- [ ] STAG4D 환경 설정
- [ ] Zero123++ 모델 다운로드
- [ ] 데이터 형식 변환 (RGBA 이미지 시퀀스)
- [ ] STAG4D 학습 실행
- [ ] 결과물 품질 비교

### Phase 3 체크리스트 (SV4D)
- [ ] SV4D 환경 설정
- [ ] SV4D 2.0 모델 다운로드
- [ ] 다각도 비디오 생성
- [ ] D-NeRF 형식으로 변환
- [ ] 4DGS 학습 및 평가

---

## 9. 관련 문서

- `docs/experiments/4dgs_background_removal_analysis.md` - 배경 제거 실험 상세 분석
- `src/patches_4dgs/alpha.py` - 가중치 기반 loss 패치
- `CLAUDE.md` - 프로젝트 개요 및 사용법

---

*최종 업데이트: 2025-02-03*
*이 문서는 Claude Code 세션에서 자동 생성됨*
