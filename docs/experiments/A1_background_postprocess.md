# A1: 배경 포함 학습 → 렌더링 후 마스킹

> 실험 일자: 2025-02-03
> 상태: ✅ 완료

---

## 1. 접근법 개요

### 1.1 문제
- 배경 제거된 이미지로 4DGS 학습 시 Densification 실패 (5,000 → 5,005 포인트)
- 원인: gradient 부족으로 포인트 증식 안됨

### 1.2 해결책 (A1)
```
학습 단계: 배경 포함 전체 이미지로 4DGS 학습 (정상 작동)
렌더링 단계: BiRefNet으로 배경 제거 후처리
```

### 1.3 장단점

| 장점 | 단점 |
|-----|------|
| 학습 정상 작동 (densification 성공) | point_cloud.ply에 배경 Gaussian 포함 |
| 기존 파이프라인 수정 최소화 | 렌더링마다 BiRefNet 추론 필요 |
| 안정적인 결과 | 추가 처리 시간 |

---

## 2. 추가된 코드

### 2.1 파일 위치
```
src/adapters/render_postprocess.py
```

### 2.2 핵심 함수

```python
def postprocess_renders(input_dir, output_dir, model_type="birefnet"):
    """
    Remove background from rendered images.

    Args:
        input_dir: Directory containing rendered PNG images
        output_dir: Directory to save background-removed images
        model_type: "birefnet" or "rembg"

    Returns:
        Number of processed images
    """
    from PIL import Image
    from src.adapters.background_remover import BiRefNetRemover, RembgRemover

    # ... 이미지 로드 및 처리 ...

    for img_path in image_files:
        # PIL Image로 직접 전달 (BGR/RGB 혼동 방지)
        img = Image.open(img_path).convert('RGB')
        rgba = remover.remove_background(img)
        Image.fromarray(rgba).save(output_file)
```

### 2.3 설계 결정

**파일 위치**: `src/adapters/`
- BiRefNet이라는 외부 도구를 사용하는 래퍼
- 기존 `background_remover.py`와 동일한 레벨

**PIL Image 직접 전달**:
- 기존 `remove_background()`는 numpy array 입력 시 BGR→RGB 변환 수행
- PIL로 열면 이미 RGB이므로 직접 전달하여 색상 변환 문제 방지

---

## 3. 실행 방법

### 3.1 전체 파이프라인

```bash
# Step 1: 배경 포함 데이터 생성 (--remove-bg 없이)
python manage.py process-unity \
    inputs/black_cat/output_cat.mp4 \
    inputs/black_cat/full_data.json \
    inputs/black_cat/original.mp4 \
    --output black_cat_with_bg --frames 40 --resize 0.5

# Step 2: 학습
python manage.py train data/black_cat_with_bg

# Step 3: 렌더링
python external/4dgs/render.py -m output/4dgs/black_cat_with_bg --skip_train --skip_test

# Step 4: 배경 제거 후처리
python src/adapters/render_postprocess.py \
    output/4dgs/black_cat_with_bg/video/ours_30000/renders
```

### 3.2 후처리만 실행 (이미 학습/렌더링 완료된 경우)

```bash
python src/adapters/render_postprocess.py \
    output/4dgs/black_cat_with_bg/video/ours_30000/renders \
    --output output/4dgs/black_cat_with_bg/video/ours_30000/renders_nobg
```

### 3.3 영상 생성 (선택)

```bash
ffmpeg -framerate 10 -i output/4dgs/black_cat_with_bg/video/ours_30000/renders_nobg/%05d.png \
    -c:v mpeg4 -q:v 5 -y renders_nobg.mp4
```

---

## 4. 실험 결과

### 4.1 학습 결과 (black_cat_with_bg)

| 항목 | 값 |
|-----|-----|
| 초기 포인트 | 1,080 |
| 최종 포인트 (30k iter) | 223,689 |
| Densification | ✅ 정상 발생 |
| 렌더링 프레임 | 35 |

### 4.2 후처리 결과

| 항목 | 값 |
|-----|-----|
| 입력 | `renders/` (35개 PNG, 배경 포함) |
| 출력 | `renders_nobg/` (35개 PNG, 고양이만) |
| 처리 시간 | BiRefNet 로딩 + 이미지당 ~0.5초 |
| 결과 품질 | ✅ 고양이 segmentation 성공 |

### 4.3 출력 경로

```
output/4dgs/black_cat_with_bg/
├── point_cloud/
│   └── iteration_30000/
│       ├── point_cloud.ply      # 배경 + 고양이 Gaussian
│       └── deformation.pth
└── video/
    └── ours_30000/
        ├── renders/             # 원본 렌더링 (배경 포함)
        └── renders_nobg/        # 후처리 결과 (고양이만)
```

---

## 5. 한계점

1. **point_cloud.ply에 배경 포함**
   - PLY 시각화 시 배경 Gaussian도 보임
   - 3D 모델 자체는 배경 분리 안됨

2. **렌더링마다 후처리 필요**
   - 새로운 각도로 렌더링할 때마다 BiRefNet 실행
   - 실시간 렌더링에는 부적합

3. **경계 품질**
   - BiRefNet의 segmentation 품질에 의존
   - 복잡한 경계(털, 반투명)에서 아티팩트 가능

---

## 6. 다음 단계

PLY 자체에서 배경 없이 고양이만 남기려면:

- **A2**: 마스크 영역에만 초기 포인트 생성
- **B3 (STAG4D)**: 배경 제거된 RGBA로 4DGS 직접 출력

---

## 7. 관련 파일

- `src/adapters/render_postprocess.py` - 후처리 스크립트
- `src/adapters/background_remover.py` - BiRefNet 래퍼
- `docs/experiments/4dgs_improvement_approaches.md` - 전체 접근법 목록

---

*최종 업데이트: 2025-02-03*
