from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.services.skill_matcher import score_abstract_skill  # noqa: E402


def _to_bool(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "leader"}


def _safe_div(a: int, b: int) -> float:
    if b == 0:
        return 0.0
    return a / b


def _compute_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    tpr = recall
    fpr = _safe_div(fp, fp + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tpr": tpr,
        "fpr": fpr,
    }


def _auc_roc(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    pts = sorted(points, key=lambda p: p[0])
    if pts[0] != (0.0, 0.0):
        pts = [(0.0, 0.0)] + pts
    if pts[-1] != (1.0, 1.0):
        pts = pts + [(1.0, 1.0)]
    area = 0.0
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        area += (x1 - x0) * ((y0 + y1) / 2.0)
    return max(0.0, min(1.0, area))


def _confusion(expected: list[bool], preds: list[bool]) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for exp, pred in zip(expected, preds):
        if pred and exp:
            tp += 1
        elif pred and not exp:
            fp += 1
        elif (not pred) and exp:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _cache_key(csv_path: Path, jd_text: str, skill: str) -> str:
    payload = f"{csv_path.resolve()}|{csv_path.stat().st_mtime_ns}|{jd_text}|{skill}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def _precompute_scores(sentences: list[str], skill: str) -> list[float]:
    out: list[float] = []
    for sentence in sentences:
        out.append(await score_abstract_skill(sentence, skill))
    return out


async def _run(
    csv_path: str,
    jd_text: str = "must have leadership",
    skill: str = "leadership",
    sweep_start: float | None = None,
    sweep_end: float | None = None,
    sweep_step: float = 0.01,
    curve_out: str | None = None,
    score_cache: str | None = None,
) -> None:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    sentences: list[str] = []
    expected: list[bool] = []

    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentence = str(row.get("sentence", "")).strip()
            if not sentence:
                continue
            sentences.append(sentence)
            expected.append(_to_bool(str(row.get("is_leader", ""))))

    if not sentences:
        print("rows=0")
        print("No samples found in dataset.")
        return

    cache_path = Path(score_cache) if score_cache else (BASE_DIR / "datasets" / "eval" / "leadership_scores_cache.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    key = _cache_key(path, jd_text, skill)
    scores: list[float]

    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("key") == key and isinstance(data.get("scores"), list):
                raw_scores = data["scores"]
                if len(raw_scores) == len(sentences):
                    scores = [float(x) for x in raw_scores]
                    print(f"score_cache=HIT:{cache_path}")
                else:
                    scores = await _precompute_scores(sentences, skill)
                    cache_path.write_text(json.dumps({"key": key, "scores": scores}, ensure_ascii=True), encoding="utf-8")
                    print(f"score_cache=MISS:{cache_path}")
            else:
                scores = await _precompute_scores(sentences, skill)
                cache_path.write_text(json.dumps({"key": key, "scores": scores}, ensure_ascii=True), encoding="utf-8")
                print(f"score_cache=MISS:{cache_path}")
        except Exception:
            scores = await _precompute_scores(sentences, skill)
            cache_path.write_text(json.dumps({"key": key, "scores": scores}, ensure_ascii=True), encoding="utf-8")
            print(f"score_cache=MISS:{cache_path}")
    else:
        scores = await _precompute_scores(sentences, skill)
        cache_path.write_text(json.dumps({"key": key, "scores": scores}, ensure_ascii=True), encoding="utf-8")
        print(f"score_cache=MISS:{cache_path}")

    if sweep_start is None or sweep_end is None:
        threshold = 0.02
        preds = [s >= threshold for s in scores]
        tp, fp, fn, tn = _confusion(expected, preds)
        metrics = _compute_metrics(tp, fp, fn, tn)
        print(f"rows={len(sentences)}")
        print(f"threshold={threshold:.4f}")
        print(f"tp={tp} fp={fp} fn={fn} tn={tn}")
        print(f"precision={metrics['precision']:.4f}")
        print(f"recall={metrics['recall']:.4f}")
        print(f"f1={metrics['f1']:.4f}")
        print(f"accuracy={metrics['accuracy']:.4f}")
        return

    thresholds: list[float] = []
    t = sweep_start
    while t <= sweep_end + 1e-12:
        thresholds.append(round(t, 6))
        t += sweep_step

    rows_out: list[dict[str, float]] = []
    roc_points: list[tuple[float, float]] = []
    for thr in thresholds:
        preds = [s >= thr for s in scores]
        tp, fp, fn, tn = _confusion(expected, preds)
        metrics = _compute_metrics(tp, fp, fn, tn)
        roc_points.append((metrics["fpr"], metrics["tpr"]))
        rows_out.append(
            {
                "threshold": thr,
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
                **metrics,
            }
        )

    best = max(rows_out, key=lambda r: (r["f1"], r["precision"], r["recall"]))
    print(f"rows={len(sentences)}")
    print(f"score_min={min(scores):.6f} score_max={max(scores):.6f}")
    print(f"sweep_start={sweep_start:.4f} sweep_end={sweep_end:.4f} step={sweep_step:.4f}")
    print(f"best_threshold={best['threshold']:.4f}")
    print(f"best_precision={best['precision']:.4f}")
    print(f"best_recall={best['recall']:.4f}")
    print(f"best_f1={best['f1']:.4f}")
    print(f"best_accuracy={best['accuracy']:.4f}")
    print(f"auc_roc={_auc_roc(roc_points):.4f}")
    print(f"avg_f1={mean([r['f1'] for r in rows_out]):.4f}")

    if curve_out:
        out_path = Path(curve_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "threshold",
                    "tp",
                    "fp",
                    "fn",
                    "tn",
                    "precision",
                    "recall",
                    "f1",
                    "accuracy",
                    "tpr",
                    "fpr",
                ],
            )
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"curve_csv={out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate abstract role classifier (leadership) from labeled sentences.")
    parser.add_argument(
        "--csv",
        default=str(BASE_DIR / "datasets" / "eval" / "leadership_sentences.csv"),
        help="CSV path with columns: sentence,is_leader",
    )
    parser.add_argument("--jd", default="must have leadership", help="JD probe sentence.")
    parser.add_argument("--skill", default="leadership", help="Abstract skill key to evaluate.")
    parser.add_argument("--sweep-start", type=float, default=None, help="Sweep start threshold.")
    parser.add_argument("--sweep-end", type=float, default=None, help="Sweep end threshold.")
    parser.add_argument("--sweep-step", type=float, default=0.01, help="Sweep step threshold.")
    parser.add_argument("--curve-out", default=None, help="CSV output path for threshold-vs-metrics curve.")
    parser.add_argument("--score-cache", default=None, help="JSON cache for precomputed scores.")
    args = parser.parse_args()
    asyncio.run(
        _run(
            csv_path=args.csv,
            jd_text=args.jd,
            skill=args.skill,
            sweep_start=args.sweep_start,
            sweep_end=args.sweep_end,
            sweep_step=args.sweep_step,
            curve_out=args.curve_out,
            score_cache=args.score_cache,
        )
    )


if __name__ == "__main__":
    main()
