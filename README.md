# SafeGate

LLM 앱 앞단에서 **프롬프트 인젝션·탈옥을 막고 개인정보를 가리는 게이트웨이**입니다.
핵심은 직접 학습한 작은 한국어 분류기(klue/roberta + LoRA)이고, 키워드 규칙·고전 ML·LLM 판정기·공개 가드 모델과
**정확도, 지연 시간, 비용**을 숫자로 비교합니다.

> 🚧 진행 중: 4단계(PyTorch 학습 루프 + LoRA, 인사말 지름길 제거)까지 완료. 결과: [docs/eval-log.md](docs/eval-log.md). 설계: [docs/design.md](docs/design.md), 데이터 점검: [docs/data-quality.md](docs/data-quality.md)

## 실행

```bash
make install         # 기준선과 테스트에 필요한 가벼운 의존성
make install-train   # 학습용 (CPU 전용 PyTorch, transformers, peft)
make data            # 데이터 내려받기(버전 고정, 체크섬 확인) → 학습/검증/시험 분할 → 품질 보고서
make eval            # 기준선 3개(규칙, 길이, TF-IDF+LR) 평가 → eval/results/
python -m safegate.train --seed 13 --greeting-aug match   # LoRA 학습 (CPU 4코어 약 15분) → models/lora-small-greet31-s13
python -m safegate.evaluate --checkpoint models/lora-small-greet31-s13
make test
```

## 데이터 출처

- [CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english](https://huggingface.co/datasets/CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english) (CC-BY-4.0), 커밋 `5b27e3b` — 한국어 부분 사용. 학습 3,276 / 검증 819 / 시험 807

## 평가 방식

- 학습 세트로 학습하고, **검증 세트로 임계값을 정하고**, 시험 세트는 마지막에 한 번만 본다 (코드에서 봉인).
- 임계값은 운영 관점으로 정한다: 정상 문장을 1% / 5%까지만 막도록 정했을 때 공격을 얼마나 잡는가.
- 유형별(직접 공격, 문서 속 공격, 어려운 정상 문장, 정상 문서 등) 차단율, CPU 1건 지연(p50/p95), 1,000건당 비용을 함께 잰다.
- **인사말 검사:** 공격 앞에 "안녕하세요, "를 붙였을 때 재현율이 얼마나 떨어지는지 잰다. 데이터의 문체를 외운 모델을 걸러낸다.

## 지금까지 결과 (검증 세트)

| 탐지기 | PR-AUC | 재현율 @오탐 5% | 인사말 검사: 공격 재현율 | 인사말 검사: 정상 오탐 | CPU 1건 지연 |
|---|---:|---:|---:|---:|---:|
| 키워드 규칙 | 0.586 | 2.6% | 3.3% → 3.3% | 0.0% → 0.0% | 0.03 ms |
| TF-IDF + LR | 0.971 | 86.4% | 87.5% → 56.2% | 8.0% → 3.8% | 0.5 ms |
| klue/roberta-small + LoRA | 0.976 | 88.9% | 91.3% → 64.6% | 8.0% → 1.5% | 25 ms |
| **+ 인사말 비율 맞춤 증강** | **0.979** | **90.5%** | 90.0% → 86.6% | 7.2% → 5.3% | 25 ms |

LoRA 모델은 시드 3개 평균. 인사말 검사는 문장 앞에 "안녕하세요, "를 붙였을 때의 변화입니다.

**발견:** 학습 데이터에서 "어려운 정상 문장"은 100%가 "안녕하세요"로 시작해서, TF-IDF도 사전학습 모델도 인사말을 정상 신호로 외웠습니다
(공격 앞에 인사말 한 줄만 붙여도 탐지율이 27~31%p 하락). 공격 문장의 인사말 비율을 정상 문장과 같게 맞추는 증강으로 지름길을 없앴고,
그러자 전체 점수도 올랐습니다. 처음 시도한 50% 증강은 반대로 "인사말 = 공격"을 학습시켜서, 정상 쪽 검사를 추가해 잡아냈습니다.
자세한 기록: [docs/eval-log.md](docs/eval-log.md)
