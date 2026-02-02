# 4DGS 배경 제거 실험 분석

> 실험 일자: 2025-02-01 ~ 02-03
> 분석 목적: 배경 제거(BiRefNet) 적용 시 4DGS 학습 실패 원인 규명

---

## 1. 실험 구성

### 실험 A: `black_cat_no_midas`
```bash
python manage.py process-unity \
    inputs/black_cat/output_cat.mp4 \
    inputs/black_cat/full_data.json \
    inputs/black_cat/original.mp4 \
    --output black_cat_no_midas --frames 40 --resize 0.5 \
    --remove-bg --no-midas
```
- **배경 제거**: 활성화 (BiRefNet)
- **MiDaS 깊이 추정**: 비활성화
- **이미지 형식**: PNG (알파 채널 포함)

### 실험 B: `black_cat_with_bg`
```bash
python manage.py process-unity \
    inputs/black_cat/output_cat.mp4 \
    inputs/black_cat/full_data.json \
    inputs/black_cat/original.mp4 \
    --output black_cat_with_bg --frames 40 --resize 0.5
```
- **배경 제거**: 비활성화
- **MiDaS 깊이 추정**: 활성화 (기본값)
- **이미지 형식**: JPG (불투명)

---

## 2. 학습 결과 비교 (기본 설정)

| 항목 | black_cat_no_midas | black_cat_with_bg |
|------|-------------------|-------------------|
| **초기 포인트 수** | 5,000 | 1,080 |
| **최종 포인트 수** (30k iter) | 5,005 | 223,689 |
| **Densification 발생** | ❌ 거의 없음 (+5) | ✅ 대규모 (+222,609) |
| **렌더링 결과** | 완전 흰색 (아무것도 안보임) | 고양이 + 배경 정상 출력 |
| **AABB (min)** | [-0.9, 11.8, 8.3] | [2.4, 5.8, 4.7] |
| **AABB (max)** | [-3.4, 5.4, -5.6] | [2.1, 0.7, -9.1] |

### 2.1 Loss 추이 비교

**black_cat_no_midas:**
```
Iteration 100: L1 loss = 0.0091, Total = 0.0091
Iteration 7000: L1 loss = 0.0020, Total = 0.0020
Iteration 30000: L1 loss = 0.0014, Total = 0.0014
```
- Loss가 매우 낮음 (투명 픽셀이 대부분이라 손실이 적게 계산됨)
- 실제 학습이 거의 진행되지 않음

**black_cat_with_bg:**
```
Iteration 100: L1 loss = 0.1174, Total = 0.1292
Iteration 7000: L1 loss = 0.0280, Total = 0.0287
Iteration 30000: L1 loss = 0.0169, Total = 0.0169
```
- 정상적인 Loss 감소 패턴
- 초기 loss가 높고 점진적으로 감소

---

## 3. 문제 원인 분석

### 3.1 핵심 문제: Densification 실패

4DGS의 Densification은 다음 조건에서 발생:
1. **gradient_accum > densify_grad_threshold** (기본값: 0.0002)
2. **iteration < densify_until_iter** (기본값: 15000)

**배경 제거 시 Densification이 실패하는 이유:**

```
[문제 흐름]
투명 배경 이미지 → 대부분 픽셀이 alpha=0 → Loss 마스킹 적용
→ 유효 픽셀 영역이 매우 작음 → Gradient가 희소함
→ gradient_accum 임계값 미달 → Densification 미발생
→ 포인트 수 정체 → 렌더링 품질 저하
```

### 3.2 Loss 마스킹의 영향 (기존 alpha.py 패치)

기존 패치 코드:
```python
# 이진 마스킹 - 배경 픽셀의 gradient = 0
mask_binary = (combined_mask > 0.5).float()
masked_render = image_tensor * mask_binary
masked_gt = gt_image_tensor[:,:3,:,:] * mask_binary
Ll1 = torch.abs(masked_render - masked_gt).sum() / valid_pixels
```

- 고양이가 차지하는 픽셀: 전체의 약 10-20%
- 나머지 80-90%는 loss 계산에서 **완전히 제외**
- 결과적으로 gradient가 매우 약함

### 3.3 초기 포인트 분포 문제

| 조건 | 초기 포인트 | 출처 |
|------|------------|------|
| MiDaS 활성화 | 1,080 | 깊이 맵 기반 3D 포인트 |
| MiDaS 비활성화 | 5,000 | 랜덤 구 분포 (fallback) |

- MiDaS가 비활성화되면 `init_random_sphere(5000)` 호출
- 랜덤 포인트는 실제 객체 위치와 무관하게 분포
- 배경 영역에 있는 포인트들은 gradient를 받지 못함

---

## 4. 해결 시도 및 결과

### 4.1 시도 1: Densification 파라미터 강제 조정

```bash
python manage.py train data/black_cat_no_midas \
    --extra="--densify_until_iter 25000 --densification_interval 50 \
    --densify_grad_threshold_coarse 0.00005 \
    --densify_grad_threshold_fine_init 0.00005 \
    --densify_grad_threshold_after 0.00005"
```

**결과:**
- 포인트: 5000 → 5108 (미미한 증가)
- 여전히 대규모 densification 실패
- gradient 자체가 부족하여 임계값을 낮춰도 효과 없음

### 4.2 시도 2: 가중치 기반 Loss 패치 (alpha.py 수정)

**수정 내용:** 배경 픽셀에도 작은 가중치(0.1)를 부여하여 gradient가 흐르게 함

```python
# [ALPHA PATCH v2] 가중치 기반 loss
bg_weight = 0.1
weights = combined_mask + bg_weight * (1.0 - combined_mask)  # min 0.1
weighted_diff = torch.abs(image_tensor - gt_image_tensor[:,:3,:,:]) * weights
Ll1 = weighted_diff.sum() / (weights.sum() + 1e-8)
```

**패치 적용 방법:**
```bash
# 1. alpha.py 수정 (src/patches_4dgs/alpha.py)
# 2. 기존 마커 제거
sed -i 's/\[ALPHA PATCH\]/[OLD_PATCH]/g' external/4dgs/train.py
# 3. 패치 재적용
python manage.py setup --model 4dgs
# 4. 확인
grep -n "bg_weight" external/4dgs/train.py
```

**결과:**
- 포인트: 5000 → 5005~5006
- 여전히 densification 실패
- bg_weight=0.1로는 gradient가 충분하지 않음

### 4.3 시도 3: 가중치 패치 + 강제 Densification 조합

```bash
python manage.py train data/black_cat_no_midas \
    --extra="--white_background \
    --densify_until_iter 25000 --densification_interval 50 \
    --densify_grad_threshold_coarse 0.00005 \
    --densify_grad_threshold_fine_init 0.00005 \
    --densify_grad_threshold_after 0.00005"
```

**결과:**
- 포인트: 5000 → 5107 (약간 개선)
- 여전히 목표(~200,000) 대비 매우 부족
- 이진 마스킹보다는 낫지만 근본적 해결 아님

---

## 5. 실험 결과 요약

| 실험 | 설정 | 포인트 변화 | 결과 |
|-----|------|-----------|------|
| 기준 (배경 포함) | 기본 | 1,080 → 223,689 | ✅ 성공 |
| v1 (이진 마스킹) | --remove-bg --no-midas | 5,000 → 5,005 | ❌ 실패 |
| v2 (강제 densify) | v1 + 낮은 threshold | 5,000 → 5,108 | ❌ 실패 |
| v3 (가중치 0.1) | bg_weight=0.1 | 5,000 → 5,006 | ❌ 실패 |
| v4 (가중치 + 강제) | bg_weight=0.1 + 낮은 threshold | 5,000 → 5,107 | ❌ 실패 |

---

## 6. 추가 가설: 픽셀 데이터 부족

**현재 데이터 구성:**
- `--frames 40` (40프레임)
- `--resize 0.5` (해상도 절반)
- 배경 제거 후 고양이만 남음 (전체 픽셀의 ~10-20%)

**비교:**
| 항목 | black_cat_with_bg | black_cat_no_midas |
|-----|------------------|-------------------|
| 유효 픽셀 비율 | 100% | ~10-20% |
| 총 gradient 양 | 많음 | 매우 적음 |
| 결과 | densification 성공 | 실패 |

**테스트 가능한 방법:**
```bash
# 고해상도로 재생성
python manage.py process-unity \
    inputs/black_cat/output_cat.mp4 \
    inputs/black_cat/full_data.json \
    inputs/black_cat/original.mp4 \
    --output black_cat_hires --frames 40 --resize 0.75 \
    --remove-bg

# 또는 resize 없이
python manage.py process-unity \
    ... --output black_cat_fullres --frames 40 --remove-bg
```

---

## 7. 결론 및 대안

### 7.1 현재 결론

**배경 제거 + 4DGS는 구조적으로 궁합이 맞지 않음:**

1. **Densification 메커니즘**: gradient 누적 기반 → 유효 픽셀이 적으면 작동 안 함
2. **랜덤 초기화 문제**: 배경 영역의 포인트들이 학습되지 않음
3. **Loss 마스킹의 한계**: 완전 제외든 가중치든 근본적 해결 아님

### 7.2 대안적 접근법

#### 방안 A: 배경 포함 학습 → 후처리 마스킹
```
학습: 배경 포함 전체 장면 학습 (정상 작동)
렌더링: BiRefNet으로 배경 제거
장점: 학습은 정상, 렌더링 품질 보장
단점: 렌더링마다 추가 처리 필요
```

#### 방안 B: 단일 객체 전용 모델 사용
- **SuGaR**: 3DGS 기반 메쉬 추출, 객체 분리에 유리
- **NeuS2**: SDF 기반, 단일 객체에 적합
- **Instant-NGP**: 더 빠른 수렴, 적은 데이터에 강함

#### 방안 C: 초기 포인트를 Foreground에 집중
```python
# 코드 수정 필요
# MiDaS 깊이맵 + alpha 마스크로 foreground 영역에만 포인트 생성
foreground_points = sample_points_in_mask(depth_map, alpha_mask)
```

#### 방안 D: bg_weight 더 높이기
```bash
# bg_weight를 0.3 또는 0.5로
sed -i 's/bg_weight = 0.1/bg_weight = 0.5/g' external/4dgs/train.py
```
- 장점: 간단
- 단점: 배경에 노이즈가 학습될 수 있음

---

## 8. 수정된 파일 목록

### 8.1 src/patches_4dgs/alpha.py
- L1 loss: 이진 마스킹 → 가중치 기반 (bg_weight=0.1)
- SSIM loss: 동일하게 가중치 적용

### 8.2 패치 적용 확인 방법
```bash
# train.py에 bg_weight가 있는지 확인
grep -n "bg_weight" external/4dgs/train.py

# 없으면 재적용
sed -i 's/\[ALPHA PATCH\]/[OLD_PATCH]/g' external/4dgs/train.py
python manage.py setup --model 4dgs
```

---

## 9. 향후 실험 계획

1. [ ] bg_weight = 0.5로 테스트
2. [ ] 고해상도 데이터 (resize 제거) 테스트
3. [ ] 배경 포함 학습 → 렌더링 시 마스킹 파이프라인 구축
4. [ ] SuGaR 또는 다른 단일 객체 모델 검토

---

*최종 업데이트: 2025-02-03*
*이 문서는 Claude Code 세션에서 자동 생성됨*
