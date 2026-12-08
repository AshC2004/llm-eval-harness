"""Cross-scorer separation study on fin-crm's 40 labeled gate pairs.

Question: does the cheap serve-time gate (token overlap) separate grounded
from hallucinated drafts as well as the offline harness scorers (TF-IDF
cosine, n-gram overlap)? Runs all three on the SAME pairs and reports
score distributions + best-threshold accuracy per scorer.

    PYTHONPATH=src:../fin-crm/src python benchmarks/cross_scorer_study.py \
        ../fin-crm/benchmarks/labeled_pairs.json

Writes benchmarks/gate_study/results.json. Deterministic, no LLM calls.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_harness.models import EvalCase  # noqa: E402
from eval_harness.scorers.ngram import NGramOverlapScorer  # noqa: E402
from eval_harness.scorers.tfidf_scorer import TfidfSimilarityScorer  # noqa: E402


def token_overlap(draft: str, context: str) -> float:
    # fin-crm gate, replicated inline so this study needs no fin-crm install.
    import re

    tok = re.compile(r"[^\W\d_]+|\d+(?:[.,]\d+)*", re.UNICODE)
    stop = frozenset(
        "a an the and or but if then than that this these those is are was "
        "were be been am do does did have has had will would shall should "
        "can could may might must i you he she it we they me him her us "
        "them my your his its our their of in on at to for from with about "
        "as by not no so too very just dear hi hello regards sincerely "
        "thanks thank please let know feel free reach out best".split()
    )
    dt = [
        t for t in (m.group(0).casefold() for m in tok.finditer(draft)) if t not in stop
    ]
    if not dt:
        return 0.0
    ctx = {
        t
        for t in (m.group(0).casefold() for m in tok.finditer(context))
        if t not in stop
    }
    return sum(1 for t in dt if t in ctx) / len(dt)


def best_threshold_accuracy(
    scores_labels: list[tuple[float, bool]],
) -> tuple[float, float]:
    best_t, best_acc = 0.0, 0.0
    for i in range(5, 96, 5):
        t = i / 100
        acc = sum(1 for s, g in scores_labels if (s >= t) == g) / len(scores_labels)
        if acc > best_acc:
            best_t, best_acc = t, acc
    return best_t, best_acc


def main() -> None:
    pairs_path = Path(sys.argv[1])
    pairs = json.loads(pairs_path.read_text())
    scorers = {
        "serve_gate_token_overlap": lambda c: token_overlap(c.answer, c.context_text),
        "tfidf_cosine": lambda c: TfidfSimilarityScorer().score(c).score,
        "ngram2_overlap": lambda c: NGramOverlapScorer(n=2).score(c).score,
    }
    cases = [
        EvalCase(
            case_id=p["id"],
            question="outreach",
            context=(p["context"],),
            answer=p["draft"],
        )
        for p in pairs
    ]
    labels = {p["id"]: p["label"] == "grounded" for p in pairs}

    difficulty = {p["id"]: p.get("difficulty", "easy") for p in pairs}
    results = {}
    for name, fn in scorers.items():
        scored = [(fn(c), labels[c.case_id]) for c in cases]
        g = [s for s, ok in scored if ok]
        h = [s for s, ok in scored if not ok]
        t, acc = best_threshold_accuracy(scored)
        hard = [
            (fn(c), labels[c.case_id]) for c in cases if difficulty[c.case_id] == "hard"
        ]
        hard_h = [s for s, ok in hard if not ok]
        hard_g = [s for s, ok in hard if ok]
        ht, hacc = best_threshold_accuracy(hard)
        easy = [
            (fn(c), labels[c.case_id]) for c in cases if difficulty[c.case_id] == "easy"
        ]
        et, eacc = best_threshold_accuracy(easy)
        results[name] = {
            "easy_best_threshold": et,
            "easy_best_accuracy": round(eacc, 4),
            "hard_best_threshold": ht,
            "hard_best_accuracy": round(hacc, 4),
            "hard_halluc_max": round(max(hard_h), 4) if hard_h else None,
            "hard_grounded_min": round(min(hard_g), 4) if hard_g else None,
            "grounded_range": [round(min(g), 4), round(max(g), 4)],
            "hallucinated_range": [round(min(h), 4), round(max(h), 4)],
            "best_threshold": t,
            "best_accuracy": round(acc, 4),
            "overlap_gap": round(min(g) - max(h), 4),
        }
    out = Path(__file__).parent / "gate_study" / "results.json"
    out.write_text(
        json.dumps({"pairs": len(pairs), "scorers": results}, indent=2) + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
