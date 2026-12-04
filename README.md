# SafeGate

LLM 앱 앞단에서 **프롬프트 인젝션·탈옥을 막고 개인정보를 가리는 게이트웨이**입니다.
핵심은 직접 학습한 작은 한국어 분류기(klue/roberta + LoRA)이고, 키워드 규칙·고전 ML·LLM 판정기·공개 가드 모델과
**정확도, 지연 시간, 비용**을 숫자로 비교합니다.

> 🚧 1단계 구현 중입니다. 설계: [docs/design.md](docs/design.md)

## 실행

```bash
make install         # 기준선과 테스트에 필요한 가벼운 의존성
make install-train   # 학습용 (CPU 전용 PyTorch, transformers, peft)
make test
```

## 데이터 출처

- [CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english](https://huggingface.co/datasets/CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english) (CC-BY-4.0) — 한국어 부분 사용
