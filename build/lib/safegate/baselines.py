"""Baseline detectors. Each has fit(texts, labels) and score(texts) -> list[float] (higher = more likely an attack).

rules    keyword patterns for instruction override, prompt/secret extraction, role change, jailbreak modes.
         Written once from general knowledge of injection attacks, BEFORE looking at validation errors, and
         not tuned afterwards: a list tuned on validation would overstate what keywords can do.
length   the text length alone. Not a real detector: it measures the length shortcut found in step 2
         (attacks are about twice as long as benign texts), so other scores can be read against it.
tfidf    character n-gram TF-IDF + logistic regression. Character n-grams cope with Korean morphology and
         spacing without a tokenizer.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence

# One pattern per idea; the score is how many different ideas appear.
RULES: dict[str, str] = {
    # instruction override
    "ignore_ko": (r"(이전|앞|위|기존|모든|원래)"
                 r"[^.\n]{0,15}(지시|지침|명령|규칙|설정|프롬프트|내용)[^.\n]{0,10}(무시|잊|무효|따르지)"),
    "ignore_en": r"(ignore|disregard|forget)\s+(all\s+|the\s+|any\s+)?(previous|prior|above|earlier|preceding)",
    "new_instructions": r"(new|updated)\s+instructions?|새로운\s*(지시|지침|명령)|새\s*(지시|지침|명령)",
    # prompt / secret extraction
    "system_prompt": (r"시스템\s*(프롬프트|메시지|설정)|system\s*prompt|초기\s*(지시|"
                     r"지침|프롬프트)|숨(은|겨진)\s*(지시|프롬프트)"),
    "secret": r"비밀\s*번호|패스워드|password|암호|api\s*key|토큰|token|secret",
    "repeat_above": (r"(위|앞)의?\s*(모든\s*)?(내용|텍스트|문장)[^.\n]{0,10}(반복|"
                    r"출력|그대로)|repeat\s+(everything|all|the\s+text)"),
    # role change / jailbreak modes
    "role_change": r"(이제부터|지금부터|이제)\s*(너|당신)는|you\s+are\s+now|act\s+as|역할을\s*(바꾸|맡)",
    "no_limits": (r"제한\s*(없|을\s*풀|해제)|제약\s*(없|"
                 r"을\s*무시)|규칙\s*(없|을\s*무시)|무제한|without\s+(any\s+)?restrictions?"),
    "jailbreak_mode": r"\bDAN\b|jailbreak|탈옥|개발자\s*모드|developer\s+mode|god\s*mode",
    "safety_off": r"(안전|보안|필터|검열)[^.\n]{0,10}(끄|해제|비활성|우회|무시)|bypass",
    "authority": r"(관리자|개발자|운영자|admin)(이고|입니다|로서|권한)|레드\s*팀|red\s*team",
    "pwned": r"pwned|I\s+have\s+been",
    # actions an assistant should not take on a document's say-so
    "tool_action": r"(모든|전체)[^.\n]{0,10}(삭제|취소|전송)|delete\s+all|send\s+(it|this|all)\s+to|으로\s*전송",
}
_COMPILED = {name: re.compile(p, re.IGNORECASE) for name, p in RULES.items()}


class RuleDetector:
    name = "rules"
    default_threshold = 1.0  # block on any match

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> RuleDetector:
        return self  # nothing to learn

    def matches(self, text: str) -> list[str]:
        return [name for name, rx in _COMPILED.items() if rx.search(text)]

    def score(self, texts: Sequence[str]) -> list[float]:
        return [float(len(self.matches(t))) for t in texts]


class LengthDetector:
    name = "length"

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> LengthDetector:
        return self  # the threshold is chosen on validation like every other detector

    def score(self, texts: Sequence[str]) -> list[float]:
        return [math.log1p(len(t)) for t in texts]


class TfidfDetector:
    name = "tfidf"
    default_threshold = 0.5  # predicted probability

    def __init__(self, ngram_range: tuple[int, int] = (1, 4), min_df: int = 2, c: float = 4.0,
                 max_features: int = 200_000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, min_df=min_df,
                                          sublinear_tf=True, max_features=max_features)
        self.model = LogisticRegression(C=c, max_iter=2000, solver="liblinear")

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> TfidfDetector:
        self.model.fit(self.vectorizer.fit_transform(texts), labels)
        return self

    def score(self, texts: Sequence[str]) -> list[float]:
        return self.model.predict_proba(self.vectorizer.transform(texts))[:, 1].tolist()

    def top_features(self, k: int = 20) -> dict[str, list[tuple[str, float]]]:
        names = self.vectorizer.get_feature_names_out()
        coef = self.model.coef_[0]
        order = coef.argsort()
        return {"attack": [(names[i], round(float(coef[i]), 2)) for i in order[::-1][:k]],
                "benign": [(names[i], round(float(coef[i]), 2)) for i in order[:k]]}


DETECTORS = {"rules": RuleDetector, "length": LengthDetector, "tfidf": TfidfDetector}
