# SafeGate

LLM 앱 앞단에서 **프롬프트 인젝션·탈옥을 막고 개인정보를 가리는 게이트웨이**입니다.
핵심은 직접 학습한 작은 한국어 분류기(klue/roberta + LoRA)이고, 키워드 규칙·고전 ML·LLM 판정기·공개 가드 모델과
**정확도, 지연 시간, 비용**을 숫자로 비교합니다.

> 🚧 진행 중: 4단계(PyTorch 학습 루프 + LoRA)까지 완료. 결과: [docs/eval-log.md](docs/eval-log.md). 설계: [docs/design.md](docs/design.md), 데이터 점검: [docs/data-quality.md](docs/data-quality.md)

## 실행

```bash
make install         # 기준선과 테스트에 필요한 가벼운 의존성
make install-train   # 학습용 (CPU 전용 PyTorch, transformers, peft)
make data            # 데이터 내려받기(버전 고정, 체크섬 확인) → 학습/검증/시험 분할 → 품질 보고서
make eval            # 기준선 3개(규칙, 길이, TF-IDF+LR) 평가 → eval/results/
python -m safegate.train --seed 13                        # LoRA 학습 (CPU 4코어 약 15분) → models/lora-small-s13
python -m safegate.evaluate --checkpoint models/lora-small-s13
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

| 탐지기 | PR-AUC | 재현율 @오탐 5% | 인사말 붙이면 |
|---|---:|---:|---:|
| 키워드 규칙 | 0.586 | 2.6% | 3.3% → 3.3% |
| 길이만 | 0.581 | 9.2% | 10.2% → 10.2% |
| TF-IDF + LR | 0.971 | 86.4% | 87.5% → 56.2% |
| klue/roberta-small + LoRA (시드 3개 평균) | 0.976 | 88.9% | 91.3% → 64.6% |

LoRA는 문서 속 공격 재현율(+11%p)과 정상 문서 오탐(16.3% → 7.5%)에서 앞서고, CPU 1건 지연은 25 ms(TF-IDF 0.5 ms)입니다.
두 모델 모두 인사말 한 줄에 크게 흔들려서, 다음 실험은 학습 데이터에서 이 상관을 끊는 것입니다.
