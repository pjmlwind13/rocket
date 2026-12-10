# Rocket Competition — 인공지능의 이해와 활용 (YCS1003), 2026-2 Project A

> **Codex 인수인계용 README** | 기준: 2026-12-10 (KST), `rocket_long_training.json` 결과까지 확인.  
> 목표: 과제 규칙을 준수하면서 **정식 대회 총점 및 R3~R6 상대평가 순위를 최대화**한다. 사용자는 수면시간을 제외한 대부분의 시간 동안 PC에 학습을 돌려 둘 수 있으므로, 실험의 계산량보다 성능 개선과 신뢰성 있는 모델 선택을 우선한다. R1·R2 통과 안정성을 확보하고 R3~R6 Tier 1을 최대한 노린다. Tier 1 달성은 보장할 수 없다.

## 0. Codex가 먼저 할 일

1. 현재 작업 디렉터리 `C:\RocketProject`에서 실제 파일과 체크포인트를 확인한다. 진행 중인 Python/Jupyter 학습이 있는지 확인하여 중복 실행하지 않는다.
2. `rocket_helper.py`, 기존 `.ipynb`, 모든 `*_optimization.json` 및 `rocket_*training.json`, `rocket_finetuning.json`(있다면)을 읽는다. README의 수치는 스냅샷이며, 더 최근의 정상 완료 결과가 우선이다.
3. 기존 최고 체크포인트의 `.zip`, `.json`, `_obs_rms.npz`가 모두 있는지, 라운드의 `env_hash`와 맞는지 검증한다. 기존 모델은 덮어쓰거나 삭제하지 않는다.
4. 다음 실험은 기존 실험과 중복되지 않도록 설계한다. 학습·평가·저장은 자동화하되 서버 제출, PC 종료, 인증 승인, 소스 삭제, 시스템 보안 변경은 사용자 동의 없이 하지 않는다.
5. 실험 종료 후 점수, 성공률, 표준편차, 사용한 설정, 실제 소요 시간, 체크포인트 위치, 오류와 다음 실험 제안을 한국어로 제공한다. 결과를 꾸며 내지 않는다.

## 1. 과제 개요 및 공식 출처

- 과목: 인공지능의 이해와 활용, YCS1003, 2026년 2학기, Project A (Rocket Competition).
- 2D 로켓을 패드 중심에 느리고 똑바르게 착륙시키거나, 마지막 라운드에서 발사탑 팔에 포획시키는 강화학습 개인 과제.
- 환경: `rocket-env` **v2026.2.1**, 채점 서버와 같은 버전 유지. 알고리즘은 PPO 또는 DQN만 사용.
- 공식 노트북: https://yggle.org/notebook/ycs1003
- 학습 로그: https://yggle.org/logs/ycs1003?semester=2026-2
- 원본 과제 가이드: 기존 채팅에 첨부된 `붙여넣은 텍스트(1).txt` (로컬에 없으면 사용자에게 원본 제공 요청). README는 원본을 요약한 것이며 규칙이 충돌할 때는 공식 안내가 우선한다.
- helper 원본: https://yggle.org/modules/rocket_helper.py (현재 사용 버전 `2026-11-17.v1`).

### 일정 (모두 KST, 2026년)

| 구분 | 기간 | 제출 |
|---|---|---|
| Playground 1~6 | 학기 내내 | 로컬 평가, 무제한 |
| Rehearsal 1~3 | 12/11 20:00 ~ 12/12 20:00 | 서버 평가, 각 3회 |
| Round 1~6 | 12/13 19:00 ~ 12/15 23:59 | 서버 평가, 각 3회 |
| Project A 학습 로그 | 11/18 00:00 ~ 12/14 23:59 | 12/15 작성분 점수 미반영 |
| LearnUs 제출 | 12/15 23:59까지 | `.ipynb` + 보기 가능 공유 링크 |

### 성적 (총 32점)

- R1, R2: 각각 성공률 70% 이상 통과 3점, 제출했지만 미통과 2점, 미제출 0점.
- R3~R6: 순위 점수 기준으로 최대 6개 tier. Tier 1부터 각각 5, 4.5, 4, 3.5, 3, 2.5점; 미제출 0점. Tier 경계는 마감 후 공개.
- 라운드 합계 최대 26점 + 학습 로그 최대 6점. 리허설은 제출 연습이며 위 정식 점수 배점에 직접 포함되지 않는다.
- 라운드당 최대 3회 정상 제출 중 **최고 성적** 반영. 평가 오류 또는 즉시 형식 거부는 기회 미차감. 시간당 업로드 30회 제한.

## 2. 라운드 환경과 채점

| 공식 라운드 | 학습 ID | 평가 횟수 | 성공 조건: 속도 / 각도 / 각속도 / 중심 거리 | 이론 최고점 |
|---|---|---:|---|---:|
| R1 기본 착륙 | `playground1` | 100 | <6 m/s / 10° / 10°/s / 50m, 성공률 ≥70% | 220 |
| R2 자세 제어 | `playground2` | 100 | <5 m/s / 10° / 10°/s / 50m, 성공률 ≥70% | 230 |
| R3 정밀 착륙 | `playground3` | 300 | <15 m/s / 10° / 10°/s / 50m | 220 |
| R4 고고도 강하 | `playground4` | 200 | <10 m/s / 10° / 10°/s / 50m | 240 |
| R5 측풍 | `playground5` | 200 | <9 m/s / 10° / 10°/s / 50m | 240 |
| R6 젓가락 포획 | `playground6` | 200 | <12 m/s / 8° / 8°/s / 25m | 280 |

- 각도·각속도·거리의 엄밀한 경계 판정은 설치된 환경 구현에 따른다.
- R6는 발사탑 팔 높이 120m를 하강 중 통과하는 순간 한 번 판정. 실패 즉시 종료, 재시도 없음. 연료 80 제한. R1~5 연료 무한.
- R5 평가 최대 풍속 ±8m/s, R6 기존 확인 환경의 일정 풍속 ±5m/s. R6 시작 고도 700m, 초기 vy -35m/s, x ±60m, 초기 theta ±25°, 초기 각속도 절댓값 8~12°/s. 실제 라운드 설정은 `helper.get_round(id)["env_config"]`에서 재확인.
- `rehearsal1`은 R1, `rehearsal2`는 R4와 같은 과제. `rehearsal3`은 별개 과제(고도 800m, 돌풍, 연료 100 제한); 정식 라운드 대응 없음. `rehearsal3`으로 학습한 모델 필요.
- 학습용 환경과 서버 평가용 환경을 반드시 분리한다.

### 점수식

- 에피소드 점수 = 종료 보상 - 연료 비용. 기본 shaping 보상은 에피소드 합이 0이 되도록 구성.
- 성공: `40 + success_soft * exp(-impact_speed / soft_v_ref) + 위치 보너스 + 연료 보너스`.
- 위치 보너스: 최대 20, 중심에 가까울수록 큼. 연료 보너스: 최대 20, 잔량 비율에 비례(R1~5는 항상 20).
- 실패: 조건에 가까울 때 부분점수 최대 40. 시간 초과는 0점에서 연료 비용 차감. 기본 연료 비용 0.05 × 사용량.
- 공식 순위 점수: `mean_score - 0.1 * std_score`. 기존 로컬 실험은 `statistics.pstdev` 사용. IQM은 참고 지표. Qualifying은 성공률 기준.
- 속도 보너스 파라미터 `success_soft / soft_v_ref`: R1 140/3, R2 150/2.5, R3 140/8, R4·5 160/8, R6 200/8. 이론 최고점은 실제 도달 가능한 목표점이라는 뜻이 아니다.

| 라운드 | 가이드상 조교 기준 설정 | 조교 최고 | 고전 PD 참고 |
|---|---:|---:|---:|
| R3 | 109 | 149 | 197 |
| R4 | 126 | 187 | 171 |
| R5 | 95 | 148 | 141 |
| R6 | 87 | 154 | 103 |

위 표는 공식 가이드의 비교용 참고 수치이며, 참가자 현재 순위나 tier 컷이 아니다. PD 제어기는 참고용이지 제출 알고리즘으로 허용된 것이 아니다.

### 관측·행동 규격 (고정)

- 관측 11개, 행동 15개(추력 5단계 × 노즐 회전 3가지), dt 0.05초, 평가 최대 800스텝, 노즐 ±8°, 최대 추력 중량 2.5배.
- 이전 진단에서 확인한 관측 순서: `[(x-tx)/900, (y-ty)/900, vx/200, vy/200, sin(theta), cos(theta), omega/(pi/2), phi/PHI_MAX, fuel_frac, wind_x/WIND_OBS_SCALE, step/max_steps]`.
- 위치·속도는 위 스케일로 물리량 복원 가능. theta는 `degrees(atan2(obs[4],obs[5]))`, omega는 `obs[6]*90` (deg/s). 종료 속도는 `info['impact_speed']`를 우선 사용.
- `info`: is_success, outcome, score, fuel_left, fuel_frac, impact_speed, wind_x, step. `missed` 하나만으로 어느 포획 조건을 위반했는지 알 수 없으므로 종료 관측과 함께 분석한다.
- PPO 관측 정규화는 유지 권장. 서버와 동일한 방식으로 체크포인트의 정규화 통계를 사용한다.

## 3. 규칙 및 작업 경계

**허용:** PPO/DQN 학습, 공식 helper의 설정 및 허용된 학습용 환경 변형, seed 변경, 반복 학습, 체크포인트 비교, 동일/다른 라운드 전이 학습. 네트워크 최대 4층·층당 1024 유닛. AI 활용 가능(실제 실험 및 로그 작성).

**금지:** 물리 상수·환경 구현·관측 및 행동 규격 변경, 채점 환경/점수식 조작, 비공개 서버 시드 탐색·맞춤 최적화, 다른 학생 가중치 사용, 모델 학습/환경 지문을 허위로 표시, 허용 알고리즘 외 제출. 본인의 노트북 발급 정보 셀 수정·삭제 금지.

공식 안내는 `resume_from`으로 이어 학습할 경우 알고리즘/네트워크 구조를 유지하고 하이퍼파라미터 변경은 새 학습으로 하라고 설명한다. 직접 PPO 학습 루프에서 학습률·clip을 바꾸거나 정규화 통계를 고정하는 방식은 일반적인 RL 기법이나 공식 가이드가 별도 구현까지 명시적으로 허용하는지는 확인되지 않았다. **별도 구현을 제출용으로 사용하기 전에 과목 담당자/최신 공식 안내로 허용 범위를 확인할 것.** 서버의 정규화 방식과 학습 시 메타데이터를 일치시켜야 하며, 임의로 제출 검증을 우회하지 않는다.

### 공식 `train_env_overrides` 허용 키

| 그룹 | 키 |
|---|---|
| `reward` | `shaping_w_dist`, `shaping_w_attitude`, `shaping_w_speed`, `fuel_penalty`, `failure_max`, `success_soft`, `soft_v_ref`, `success_position`, `success_fuel` |
| `success` | `v_max`, `theta_max_deg`, `omega_max_deg`, `zone_r` |
| `init` | `y`, `vy_range`, `x_range`, `theta_range_deg`, `omega_abs_range_deg` |
| `wind` | `mode`, `max_speed`, `ou_theta`, `ou_sigma` |
| `fuel` | `capacity` |
| `catch` | `x_tower`, `y_arm` |
| 최상위 | `max_steps` |

기본 shaping 거리/자세/속도 가중치 20/10/10. `train_env_overrides`는 깊은 병합이므로 일부 키만 적으면 된다. `helper.check_config(config)`로 확인. **위 변형은 학습에만 적용**하며 평가에는 항상 원래 라운드 설정 사용.

## 4. 로컬 개발 환경과 파일 관리

- Windows 11, PowerShell/CMD, VS Code Jupyter, 작업 폴더 `C:\RocketProject`.
- 기존 `.venv`: Python 3.11.9. CPU 학습. PC: Ryzen 7 9800X3D, RTX 5080, RAM 32GB. 기존 PyTorch CPU 설치를 활용한다. helper는 모델 학습과 평가에서 CPU를 명시적으로 사용한다. GPU 강제 전환이나 패키지 재설치 불필요.
- 기존 설치/인증 문제는 해결된 상태였으나 현재 환경은 직접 확인할 것. `rocket-env[sb3] @ git+https://github.com/essohn/rocket-env.git@v2026.2.1` 버전 고정. 인증 토큰/계정 정보는 README나 소스 저장소에 추가하지 않는다.
- 체크포인트 루트: `./rocket/checkpoints/` (= `C:\RocketProject\rocket\checkpoints\`). 보통 실험명/실행시각/조건별 하위 폴더를 사용한다.
- 노트북 파일: `proj_rocket_lab_2026-09-05.v1_2026120024.ipynb` (현재 로컬 파일명이 다르면 실제 파일 우선).
- 한 체크포인트 = `checkpoint_...zip` + 같은 stem의 `.json` + 같은 stem의 `_obs_rms.npz` (PPO 관측 정규화 사용 시). 모두 같이 보존한다. zip 단독 제출 금지.
- 기존 `.ipynb`에 실험 셀을 H(영상 확인) 위에 추가하는 방식으로 작업해 왔다. 새 런타임에서는 발급 정보 → A(설치/기본 설정) → B(저장 경로) → C(인증) → E(훈련 설정) 후 필요한 셀만 실행. **Run All 금지**: 이전 장시간 실험이 다시 시작될 수 있다. Codex가 별도 실행 스크립트를 작성하는 경우에도 실험 코드와 설명이 최종 노트북에 남게 한다.
- 인증은 `helper.authenticate()`를 통해 본인이 브라우저에서 승인한다. 런타임별 인증, 유효 기간 3일. 승인 코드나 토큰을 기록하지 않는다.
- 기존 실험은 100만 스텝당 대략 8~15분(평가/네트워크/환경에 따라 다름), 최신 1,600만 스텝 실험 시간 합 약 143.23분. 새 작업의 ETA는 실제 속도로 갱신.

## 5. 현재까지 가장 좋은 제출 후보 (2026-12-10 스냅샷)

아래 점수는 **로컬 평가**이며 서버 성적이 아니다. 서로 다른 평가 seed의 점수를 직접 비교해 개선을 확정하면 안 된다. `score_...` 파일명 숫자는 학습 중 20판 평균이지 최종 순위 점수가 아니다.

| 라운드 | 순위 점수 | 평균 | 표준편차 | 성공률 | 평가 조건 |
|---|---:|---:|---:|---:|---:|
| R1 | 통과형 | 105.77 | — | 95.50% | 200판, seed 80000 |
| R2 | 통과형 | 111.84 | — | 98.50% | 200판, seed 80000 |
| R3 | 126.06 | 127.38 | 13.24 | 100% | 300판, seed 120000 |
| R4 | 169.43 | 170.97 | 15.43 | 99.50% | 200판, seed 140000 |
| R5 | **139.64** | 146.00 | 63.57 | 84% | 300판, seed 410000 |
| R6 | **117.53** | 121.18 | 36.48 | 87% | 300판, seed 410000 |
| rehearsal3 | **107.57** | 113.13 | 55.60 | 74% | 300판, seed 410000 |

### 정확한 모델 경로 (프로젝트 루트 기준)

R1·R2는 이전 대화 기록에서 복원한 경로/결과이며 해당 JSON 원본은 이번 README 작성 환경에 없어 로컬에서 재검증 필요. 나머지는 첨부된 원본 결과 JSON에서 확인했다.

**R1**

```text
./rocket/checkpoints/r1_optimization/20261205_042528/A_low_lr/checkpoint_2026120024_20261205_043421_850000_score_96.8.zip
```

**R2**

```text
./rocket/checkpoints/r2_optimization/20261205_045732/B_transfer/checkpoint_2026120024_20261205_051816_1800000_score_113.2.zip
```

**R3**

```text
./rocket/checkpoints/r3_reward_optimization/20261205_200300/B_soft_landing/checkpoint_2026120024_20261205_202331_1950000_score_122.8.zip
```

**R4**

```text
./rocket/checkpoints/r4_optimization/20261205_204253/D_combined/checkpoint_2026120024_20261205_212138_700000_score_175.4.zip
```

**R5**

```text
./rocket/checkpoints/rocket_long_training/20261210_194835/D_R5_small_exploration/checkpoint_2026120024_20261210_210643_1400000_score_153.9.zip
```

**R6**

```text
./rocket/checkpoints/rocket_long_training/20261210_194835/F_R6_small_exploration/checkpoint_2026120024_20261210_220856_2800000_score_116.3.zip
```

**rehearsal3**

```text
./rocket/checkpoints/rocket_long_training/20261210_194835/B_rehearsal3_transfer_R4/checkpoint_2026120024_20261210_202625_2600000_score_100.5.zip
```

### 최고 모델의 학습 설정

공통: PPO, lr 3e-4, n_steps 2048, 관측/보상 정규화 True, n_epochs 10(기본). 실제 저장 모델의 파라미터가 우선한다.

| 라운드 | gamma | net | batch | ent_coef | seed | 학습 특이사항 |
|---|---:|---|---:|---:|---:|---|
| R1 | .995 | [64,64] | 64 | 0 | 0 | 85만 스텝 체크포인트 |
| R2 | .995 | [64,64] | 64 | 0 | 0 | R1 전이 학습, 누적 180만 |
| R3 | .995 | [64,64] | 64 | 0 | 0 | scratch 95만에서 이어 학습, shaping_w_speed=40, 누적 195만; gamma 등은 실제 모델 확인 |
| R4 | .999 | [64,64] | 64 | 0 | 0 | shaping_w_speed=40, 70만 |
| R5 | .999 | [64,64] | **256** | **.01** | 0 | shaping_w_speed=40, 학습 wind.max_speed=12, 140만 (300만 계획 중) |
| R6 | .999 | [64,64] | **256** | **.01** | 2 | 기본 보상, 280만 (300만 계획 중) |
| rehearsal3 | .999 | [64,64] | 64 | 0 | 0 | R4 전이, shaping_w_speed=40, 누적 260만 |

## 6. 실험 이력과 교훈

실험 파일은 프로젝트 루트의 JSON에서 상세 확인. 이전 설정을 무작정 반복하지 말 것. 숫자는 각 실험의 독립 평가 세트 기준.

| 실험 파일 | 핵심 결과 |
|---|---|
| `gamma_results.json`, `gamma_validation.json` | R1 gamma .95/.99/.995/.999를 시험. 3 seed 검증 성공률 .99 평균 61.67%, .995 평균 76%. 장기 보상에 대한 gamma의 영향과 seed 편차 확인. |
| `r1_optimization.json` | 낮은 lr=.0003, gamma=.995, net64×2, ent0이 95.5%. R1 추가 최적화 우선순위 낮음. |
| `r2_optimization.json` | scratch 72%, R1 전이 98.5%. 전이의 성공 사례. |
| `r3_optimization.json` | scratch 98.67%, R1 전이 100%, R2 전이 0%. 같은 착륙 과제라도 negative transfer 가능. |
| `r3_reward_optimization.json` | scratch에서 이어 학습하며 speed40 적용: 126.06점/100%. 거리 보상40이나 기본 보상 추가 학습은 기존 대비 효과 낮음. |
| `r4_optimization.json` | gamma .995/기본 121.63점, .999/기본 -0.65, .995/speed40 88.44, .999/speed40 **169.43**. 단일 조건 결과를 모든 seed로 일반화하지 말 것. |
| `r5_optimization.json` | gamma .999+speed40+wind12 scratch **127.15점/81%**, wind 확대 없이 44.83점, R4 전이는 0% 또는 25% 성공. |
| `r5_final_optimization.json` | 기존 최고 모델 +200만 이어 학습 15.75점/10%, 새 seed1 110.91점/75.67%. 기존 모델 유지. |
| `r5_advanced_optimization.json` | lr1e-4, net128, wind10/16, attitude20, seed2 등 새 학습 100만. 기존 최고 미달. 낮은 lr로 처음부터 학습하는 것과 낮은 lr 미세조정은 다른 실험임. |
| `r6_optimization.json` | gamma .999 기본 보상 56.95점/42%, speed40은 22~31.5% 성공. |
| `r6_advanced_optimization.json` | net256 seed0 87.39점/63%, net64 seed2 91.28점/66.33%. distance40 실패, attitude20 낮음. |
| `r6_final_optimization.json` | net256 seed2/3, lr1e-4, net128 조합: 기존 seed2보다 낮음. |
| `rocket_failure_analysis.json` | 기존 R5와 R6의 실패 관측을 200판씩 분석. 아래 참고. |
| `rocket_targeted_optimization.json` | R6 wind7.5, speed20, 동시 적용 각각 30.67%,49%,0%; R5 초기 x±80 46.33%. 기존 미달. |
| `rocket_checkpoint_sweep.json` | R5 300개, R6 480개 체크포인트 24→100→300판 선별. 당시 기존 모델이 최종 1위. R6 대형 모델 75만도 후보로 발견. |
| `r6_curriculum_optimization.json` | 풍속 ±2.5→3.5→5, 50만+50만+100만 계획. 1·2단계 선정 모델 성공률 0%, 다음 단계 진행 기준 없었음. 최종 신규 최고 17.87점/13%, 기존 96.14점/69.33%. 커리큘럼 일반의 실패로 단정 금지. |
| `rehearsal3_optimization.json` | scratch speed40 48.43점/32.33%, 대형 신경망 7.69점, 기본 보상 seed2 0%. |
| **`rocket_long_training.json`** | 아래 최신 실험. 세 라운드 모두 신규 최고 기록. |
| `rocket_finetuning.json` | 직전 채팅에서 코드를 제안했으나 아직 결과 파일 미확인. 실행/완료/효과를 가정하지 말 것. |

### 최신 장기 학습: `rocket_long_training.json`

총 6개 실험, 1,600만 계획 스텝, 오류 0개. 실험별 소요시간 합 143.23분(초기 baseline 평가 등 제외). 동일 300판 seed 410000 비교.

| 실험 | 라운드 | 학습량 | 순위 점수 | 성공률 |
|---|---|---:|---:|---:|
| A 대형 PPO | rehearsal3 | 200만 | -0.23 | 0% |
| B R4 전이 | rehearsal3 | 200만 추가 | **107.57** | 74% |
| C net256 | R5 | 300만 | 130.13 | 85.67% |
| D net64 | R5 | 300만 | **139.64** | 84% |
| E net256 | R6 | 300만 | -0.57 | 0% |
| F net64 | R6 | 300만 | **117.53** | 87% |

R5 기존 127.16 → 139.64 (+12.49점), R6 기존 89.36 → 117.53 (+28.18점), rehearsal3 기존 46.07 → 107.57 (+61.50점). 새 모델이 좋아진 것은 확인했지만 batch, entropy, 학습량을 동시에 바꿨으므로 개별 변수의 인과 효과는 아직 불확실하다. R5 C는 성공률과 낮은 분산에서 강점이 있어 예비 후보로 남길 것.

### 과거 실패 진단 (새 모델에 그대로 적용하면 안 됨)

- R5 당시 최고: 166/200 성공, 실패 34건 모두 접지 속도 9m/s 이상. 16건은 속도만 위반. 성공/실패 속도 중앙값 5.08/53.83m/s. 초기 x가 멀수록 당시 성공률 감소.
- R6 이전 E_seed2: 124/200 성공, missed 71, timeout 5. missed 중 61건 속도 12m/s 이상, 11건 중심 25m 이상. 양의 바람 +2~4m/s 성공률 7/44, +4~5m/s 0/25. 연료 소진 없음.
- R6 이전 C_large_net: 114/200 성공. missed 86건 중 68건 중심 거리 위반. 속도와 위치 약점이 서로 다른 모델임.
- 이 진단은 seed 280000~280199의 **이전 모델** 결과. 최신 R5 D와 R6 F의 실패를 새로 분석해야 한다. 종료 시점 통계만으로 실패가 시작된 시점이나 원인을 단정하지 않는다.

## 7. helper 사용법과 주의 사항 (실제 소스 기준)

```python
import rocket_helper as helper

# 인증된 동일 런타임에서
config = helper.make_config(
    round_id="playground5", algo="PPO", total_timesteps=3_000_000,
    gamma=0.999, learning_rate=3e-4,
    policy_kwargs={"net_arch": [64, 64]},
    n_steps=2048, batch_size=256, ent_coef=0.01,
    normalize_obs=True, normalize_reward=True, seed=0,
    train_env_overrides={"reward": {"shaping_w_speed": 40.0},
                         "wind": {"max_speed": 12.0}},
)
# 새 고유 디렉터리를 사용. 아래는 예시이며 자동 실행하지 말 것.
# helper.do_learn(config, experiment_dir, save_freq=50_000, n_eval_episodes=20)
```

- `helper.make_config(**overrides)` 기본: PPO, lr3e-4, gamma.999, net[256,256], batch256, ent.01, n_steps2048, n_epochs10, norm obs/reward True. 교수 노트북 E 셀의 의도적으로 약한 기본 설정(gamma.95, lr1e-3, net64×2, batch64, ent0)과 다르다.
- `helper.do_learn(config, checkpoint_dir, resume_from=None, save_freq=20_000, n_eval_episodes=20)` → model. 저장 콜백은 고정 seed 90000~의 평균 점수로 `_best`를 선정한다. 파일명 자기평가 최고점만 믿지 말 것.
- `helper.list_checkpoints(dir, verbose=False)` → 경로 문자열 리스트, 자기평가 평균 기준 내림차순, **비재귀**. `_best`는 일반 체크포인트 복제본일 수 있음. 하위 폴더는 `Path.rglob` 등으로 검색하고 모델·메타·정규화 파일 확인.
- `helper.get_round(id)` → 서버 라운드 정의 또는 None. `helper._resolve_env_config(config)` → `(train_cfg, eval_cfg)`, 깊은 병합.
- `helper.env_hash(cfg)` → 평가 환경 지문(seed·livery 제외). 학습과 평가의 과제 지문이 맞는 체크포인트만 제출.
- `helper._checkpoint_meta(path)` → 체크포인트 JSON. `helper._load_for_eval(path)` → `(model, normalize_fn)`; 정규화 통계가 없으면 실패할 수 있음.
- `helper._rollout(model, normalize_fn, cfg, n_episodes, seed_base)` → `(scores, outcomes)`; outcomes는 bool 성공 여부. 점수는 에피소드 전체 reward 합계. 평가 deterministic=True.
- `helper._make_env(cfg)` → gym 환경. custom 진단에서 사용하고 종료 후 close.
- `helper._make_train_env(config, train_cfg)` → `(env, venv)`, PPO 정규화 적용 시 둘은 VecNormalize 객체. DQN에서는 helper가 정규화를 사용하지 않는다.
- `helper._make_callback(eval_cfg, checkpoint_dir, config, train_cfg, save_freq, n_eval_episodes, venv)` → 저장/평가 callback. private API는 버전 변경 가능하므로 실제 소스를 확인.
- `helper.make_video(round_id_or_preset, checkpoint_dir, auto_select_best=True, n_episodes=8, out="rocket.mp4", fps=20)`는 직접 `target_model_path`를 받지 않음. 후보를 특정하려면 실제 구현에 맞게 선택.

### 이어 학습에서 발견한 주의점

- `resume_from` 사용 시 `PPO.load`가 기존 하이퍼파라미터·옵티마이저를 불러온다. `config`에서 lr/gamma/batch/ent 값을 바꿔도 실제 모델은 기존 값으로 학습한다. `net_arch`까지 다르면 메타데이터와 실제 구조 불일치 가능. 이어 학습에는 원래 모델 구조/설정을 기재.
- `reset_num_timesteps=False`이므로 체크포인트 파일명에는 기존 스텝을 포함한 누적 수가 기록된다.
- helper의 `_save_obs_rms`는 mean/var/clip_obs/epsilon만 저장한다. `_load_obs_rms`는 mean/var만 복원하고 count 및 보상 정규화 통계는 복원하지 않는다. 이것이 이전 이어 학습의 불안정성에 기여했을 가능성은 있으나 아직 인과 검증 안 됨.
- 직전 채팅에서 5개 라운드 × 3종(3e-5/clip.10, 1e-4/clip.10, 3e-5/clip.05), 각 30만 스텝의 직접 PPO 미세조정 코드(`rocket_finetuning.json`)를 제안했다. 원본 관측 정규화 평균/분산 고정, 보상 통계 새 수집, 25k 저장, 최종 400판 비교. 결과 미확인이고 별도 PPO 구현의 과목 규칙 적합성을 먼저 확인한다. 이미 실행 중이면 중복 실행 금지.

### 검증 방법 예시 (서버 제출하지 않음)

```python
import statistics

info = helper.get_round(round_id)
assert info is not None
cfg = info["env_config"]
model, norm = helper._load_for_eval(str(model_path))
assert model is not None
scores, outcomes = helper._rollout(model, norm, cfg, n_episodes=300,
                                    seed_base=460000)
mean = statistics.mean(scores)
std = statistics.pstdev(scores)
rank = mean - 0.1 * std
success_rate = sum(outcomes) / len(outcomes) * 100
```

## 8. 이후 최적화 로드맵

사용자 목표는 시간 절약이 아니라 높은 최종 점수. 2~6시간 실험 묶음으로 자동 실행하되, 학습 중 최고 체크포인트를 주기적으로 보존하고 저장/오류 상황을 기록한다. 서버 마감과 제출 가능 시간을 침해하지 않도록 계획을 조정한다.

1. **최신 결과 확인:** `rocket_finetuning.json` 또는 더 최근 결과가 생성되었는지 확인. 정상 완료한 실험만 반영. 기존 baseline보다 신규 모델이 독립 검증에서 개선될 때만 최고 후보 교체.
2. **R3·R4 확장:** 아직 최신 batch256/ent.01 소형 PPO 장기 학습을 R3·R4에서 체계적으로 검증하지 않았다. 각각 기존 보상/환경을 유지한 채 seed 0/1/2 등으로 200~300만 스텝 fresh 실험, 필요한 경우 조합을 분리 비교. R3는 성공률 100%인 현재 모델의 접지 속도·정밀도 개선에 집중. R4는 기존 169점 이상 도전.
3. **R5·R6 추가 seed:** 가장 성공적이었던 net64, batch256, ent.01, gamma.999 설정을 유지한 seed 1/3/7 등 fresh 모델 및 장기 학습. R5의 speed40/wind12, R6 기본 보상을 첫 기준으로 삼는다. 100만 이상 학습해도 완전히 실패하는 run은 합리적인 기준으로 중단하고 다른 seed로 전환하는 방안 고려.
4. **정밀 개선:** 가이드 허용 범위 내에서 학습용 `success_soft`, `soft_v_ref`, `success_position` 등 보상 구조 실험. 현재 최고 모델의 속도/거리/자세/연료 분포와 실패 유형부터 새로 측정. 이어 학습은 기존 하이퍼파라미터를 유지하는 공식 helper 방식 우선. 별도 fine-tuning 기법은 승인 확인 후.
5. **커리큘럼 재설계:** 다시 시도한다면 낮은 초기 고도, 완화된 초기 기울기·포획 조건 등 공식 허용 변수만 학습 중 조정. 이전 단계 충분한 성공률(예: ≥70%, 독립 100판)을 충족했을 때 다음 단계로 넘어가는 기준. 달성 못 하면 제한된 추가 학습 또는 새 seed. 마지막에 반드시 고정된 실제 평가 조건으로 검증.
6. **DQN 탐색:** 지금까지 PPO만 실험했음. 가이드 권장 gamma .99, 버퍼 20만, seed 여러 개, _best 보존. 우선 짧은 pilot으로 성능 확인 후 추가 시간 배분. helper가 DQN에서 VecNormalize를 사용하지 않는 점 주의.
7. **모델 확정:** 동일 평가 seed(예: 450000/460000 계열의 공개 로컬 독립 세트)에서 300~500판 비교하고 새 holdout으로 교체 후보 재확인. 여러 후보의 평균/표준편차/성공률과 실패 분포를 비교. 이전 실험 seed를 계속 사용하여 과적합하지 않도록 신규 검증 세트를 따로 보관. 서버 비공개 seed는 추측/접근하지 않는다.
8. **정식 라운드:** 일정 시작 후 각 라운드의 검증된 후보를 우선 제출하고 실제 순위/남은 기회를 확인. 모든 기회를 즉시 소진하지 않으며, 개선된 모델 또는 독립 검증에서 경쟁력 있는 대체 후보에 사용. R1·R2는 통과 확보 후 R3~R6 집중.

### 자동 실행 코드 요구사항

- 실험별 고유 디렉터리와 JSON 저장, 임시 파일 → `os.replace`로 결과 원자적 저장 권장. 파일명/실험 ID/seed/환경 설정/실제 학습량/부모 체크포인트 기록.
- 저장 주기 대략 25k~100k 스텝(실험 목적에 맞춤). 체크포인트 목록은 누락 검사 및 중복 제외. 40~60판 예비평가 → 100~150판 재선별 → 300~500판 최종 검증. 자원 여유 시 후보 폭 넓히기.
- 실행 전 필수 파일, 인증, 저장 공간, 버전 확인. 실험 실패 시 오류를 JSON에 저장하고 다른 독립 실험을 계속할 수 있도록 하되, 전제조건 실패는 즉시 중단.
- 전체 스텝 및 현재 실험 기준 진행률, 실제 측정 속도 기반 ETA 출력. 중간 저장과 재시작 기능 권장. 예상 시간은 추정임을 명시.
- 자동 종료 기본 `False`. 사용자가 명시적으로 원할 경우 모든 실험과 결과 저장이 정상 종료했을 때만 `shutdown /s /t 60` 사용. 강제 종료 `/f` 금지. 취소 `shutdown /a`. 최종 제출 노트북에는 종료 명령 제거 또는 비활성화.
- 원본 체크포인트·노트북 발급 정보·환경 라이브러리 보호. 실험 결과 JSON, 코드, 로그를 그대로 남긴다.

## 9. 제출 절차와 학습 로그

### 서버 제출 (사용자 확인 후에만)

1. `helper.get_available_rounds()`로 실제 상태·기간·라운드 ID 확인.
2. 후보 zip/메타/정규화 통계가 같은 stem인지 확인하고 해당 라운드의 `env_hash`와 대조. 학습에 실제 사용한 설정으로 `config` 준비.
3. 모델을 지정하여 공식 helper로 포장/제출. 일반 SB3 zip을 직접 업로드하지 않는다.

```python
# 예시: 제출 시점과 사용자 승인을 확인한 뒤에만 실행
# helper.submit_model_to_server(
#     rounds=["round5"], config=actual_training_config,
#     checkpoint_dir=CHECKPOINT_DIR, target_model_path=str(best_path))
```

`helper.shortlist(round_id, checkpoint_dir, top_k=5, n_episodes=100)`는 일반 후보 선별용이나 이전 최고 후보 경로를 명시하면 비재귀 검색 누락을 방지할 수 있다. 정식 서버 제출 결과/리더보드가 진짜 성적이다. Playground 점수의 온라인 기록도 외부 제출이므로 사용자 요청 없이 하지 않는다.

### LearnUs (12/15 23:59까지)

- 기존 개인 발급 노트북의 실험 기록과 코드 유지. 실패/오류 셀도 남겨도 됨.
- 최종 `.ipynb` 파일과 노트북 보기 가능 공유 링크를 제출. 로컬에서 작업했으므로 Colab 업로드 후 일반 액세스 `링크가 있는 모든 사용자` / `뷰어` 확인. 공개 공유 전 토큰/비밀번호 등 비밀정보 출력 제거. 공식 발급 정보 셀은 보존.
- 체크포인트는 Yggle 서버로 제출했으므로 LearnUs에 별도 업로드하지 않는다.

### 학습 로그 (12/14 23:59까지)

- Project A 태그, 최소 20자, 하루 최대 10개 점수 반영. 기간 초반 로그 가중치 2배에서 마지막 날 1배까지. helper 자동 Training Started/Finished 로그는 점수 미반영.
- 공식 가이드의 Reflection 본문 작성 형식: `역추진 호흡` 표현 1회 자연스럽게 포함. AI 프롬프트 기록에는 넣지 않음.
- 실험마다 가설 → 변경 사항 → 동일 조건 수치 → 해석 및 한계 → 다음 실험을 기록. 실제 관측한 수치만 사용하고 원인에 대한 추정과 확인된 사실 구분. 로그 초안은 사용자 검토 후 제출한다.

## 10. 참고 및 이 README의 한계

- 작성 근거: 공식 가이드 원문, `rocket_helper.py` 원본 소스(2026-11-17.v1), 사용자가 제공한 gamma/R3~R6/rehearsal3/장기 학습 결과 JSON, 이전 대화에서 기록한 R1/R2 경로 및 결과. R1/R2 원본 결과 JSON 및 실제 모델 파일은 이번 문서 작성 환경에서 검증하지 못했다.
- 실제 Windows 프로젝트 폴더의 설치 상태, 체크포인트 파일 존재, 로그인 상태, 정식 리더보드 및 최신 미세조정 결과는 확인하지 못했다. Codex는 로컬에서 먼저 검증한다.
- 이 README는 현재까지의 맥락을 전달하기 위한 자료다. 새 실험 결과가 생기면 최고 후보와 이력 표를 갱신하되 기존 기록을 잃지 않는다.
