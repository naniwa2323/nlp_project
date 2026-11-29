"""
Part 3: Boundary Detection & End-to-End Evaluation for BERT vs. TF-IDF Baseline.
- Reads precomputed chunk probabilities (bert_val_predictions.csv / bert_test_predictions.csv)
- Tunes (threshold, min_length) on Validation set (2,084 articles) without data leakage
- Evaluates both Fixed (th=0.4, min_len=100) and Tuned settings on Test set (2,608 articles)
- Also evaluates 80%-trained TF-IDF baseline on the exact same articles for a fair controlled comparison
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_classifier import SEED, build_pipeline, load_chunks

# パス設定
DATA_DIR = ROOT / "data" / "processed"
BERT_DIR = ROOT / "bert_results"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)


def get_ground_truth_labels(text: str, nchar_real: int, isfake: int) -> np.ndarray:
    """記事の文字単位の正解ラベル配列（0: Human, 1: AI）を生成する。
    - isfake == 0 (Class 0: Human only) -> すべて 0
    - isfake == 2 (Class 2: AI only)    -> すべて 1
    - isfake == 1 (Class 1: Human + AI) -> 先頭 nchar_real 文字が 0、残りが 1
    """
    n = len(text)
    y = np.zeros(n, dtype=np.int32)
    if int(isfake) == 2:
        y[:] = 1
    elif int(isfake) == 1:
        split_pos = max(0, min(int(nchar_real), n))
        y[split_pos:] = 1
    return y


def aggregate_and_smooth(
    article_len: int,
    chunks_df: pd.DataFrame,
    threshold: float = 0.4,
    min_length: int = 100,
) -> np.ndarray:
    """Part 3 の3ステップ境界検出アルゴリズム：
    1. Probability Averaging: 重複チャンクの予測確率を文字単位で平均化
    2. Threshold: 閾値以上で AI (1)、未満で Human (0) に2値化
    3. Smoothing: min_length 未満の短い区間を隣接区間に統合して平滑化
    """
    prob_sum = np.zeros(article_len, dtype=np.float64)
    prob_cnt = np.zeros(article_len, dtype=np.float64)

    for row in chunks_df.itertuples(index=False):
        s = max(0, int(row.start_char))
        e = min(article_len, int(row.end_char))
        if e > s:
            prob_sum[s:e] += float(row.ai_prob)
            prob_cnt[s:e] += 1.0

    # カバーされていない文字がある場合のフォールバック（直近値で補完）
    char_probs = np.zeros(article_len, dtype=np.float64)
    valid = prob_cnt > 0
    if np.any(valid):
        char_probs[valid] = prob_sum[valid] / prob_cnt[valid]
        # 末尾端数などが未カバーの場合は最後の有効確率を引き継ぐ
        last_valid_idx = np.where(valid)[0][-1]
        if last_valid_idx + 1 < article_len:
            char_probs[last_valid_idx + 1 :] = char_probs[last_valid_idx]

    # Step 2: 閾値判定
    preds = (char_probs >= threshold).astype(np.int32)

    # Step 3: 最小区間長（min_length）による平滑化（短い断片区間を反転統合）
    if min_length > 0 and article_len > 0:
        changed = True
        while changed:
            changed = False
            # 連続する同一ラベルの区間（Run-Length）を抽出
            runs = []
            start = 0
            for i in range(1, article_len):
                if preds[i] != preds[start]:
                    runs.append((start, i, preds[start]))
                    start = i
            runs.append((start, article_len, preds[start]))

            if len(runs) <= 1:
                break

            # 最も短い区間が min_length 未満であれば隣接ラベルに統合
            shortest_idx = int(np.argmin([r[1] - r[0] for r in runs]))
            s_idx, e_idx, lbl = runs[shortest_idx]
            if (e_idx - s_idx) < min_length:
                preds[s_idx:e_idx] = 1 - lbl
                changed = True

    return preds


def classify_article_type(pred_chars: np.ndarray) -> int:
    """文字単位予測から記事タイプ（0: Human only, 1: Mixed, 2: AI only）を判定。"""
    has_human = np.any(pred_chars == 0)
    has_ai = np.any(pred_chars == 1)
    if has_human and has_ai:
        return 1
    elif has_ai:
        return 2
    else:
        return 0


def find_boundaries(labels: np.ndarray) -> list[int]:
    """ラベルが切り替わる境界インデックスのリストを返す。"""
    return [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def evaluate_articles(
    articles_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    threshold: float,
    min_length: int,
) -> dict:
    """全記事に対して Part 3 の4つの公式評価指標を算出する。"""
    text_col = next(c for c in ["context", "text", "article", "body"] if c in articles_df.columns)
    grouped_chunks = {str(k): g for k, g in preds_df.groupby("id")}

    total_chars = 0
    correct_chars = 0
    correct_types = 0

    mixed_total = 0
    mixed_detected = 0
    boundary_errors = []

    for row in articles_df.itertuples(index=False):
        art_id = str(row.id)
        text = str(getattr(row, text_col))
        true_type = int(row.isfake)
        nchar_real = int(getattr(row, "nchar_real", len(text)))

        y_true = get_ground_truth_labels(text, nchar_real, true_type)
        art_chunks = grouped_chunks.get(art_id)
        if art_chunks is None or len(art_chunks) == 0:
            y_pred = np.zeros(len(text), dtype=np.int32)
        else:
            y_pred = aggregate_and_smooth(len(text), art_chunks, threshold=threshold, min_length=min_length)

        # 1. Character Accuracy
        total_chars += len(y_true)
        correct_chars += int(np.sum(y_true == y_pred))

        # 2. Article Type Accuracy
        pred_type = classify_article_type(y_pred)
        if pred_type == true_type:
            correct_types += 1

        # 3 & 4. Boundary Detection Rate & Boundary MAE (Mixed記事: isfake == 1 が対象)
        if true_type == 1:
            mixed_total += 1
            true_bounds = find_boundaries(y_true)
            pred_bounds = find_boundaries(y_pred)
            if len(pred_bounds) > 0 and len(true_bounds) > 0:
                mixed_detected += 1
                # 真の境界（通常1箇所: nchar_real）に最も近い予測境界との絶対誤差
                tb = true_bounds[0]
                nearest_pb = min(pred_bounds, key=lambda pb: abs(pb - tb))
                boundary_errors.append(abs(nearest_pb - tb))

    char_acc = (correct_chars / total_chars * 100.0) if total_chars > 0 else 0.0
    type_acc = (correct_types / len(articles_df) * 100.0) if len(articles_df) > 0 else 0.0
    det_rate = (mixed_detected / mixed_total * 100.0) if mixed_total > 0 else 0.0
    mae = float(np.mean(boundary_errors)) if len(boundary_errors) > 0 else float("nan")

    return {
        "threshold": threshold,
        "min_length": min_length,
        "char_acc": char_acc,
        "type_acc": type_acc,
        "det_rate": det_rate,
        "mixed_detected": mixed_detected,
        "mixed_total": mixed_total,
        "boundary_mae": mae,
    }


def main():
    # 1. 記事データの読み込み
    train_arts = pd.read_csv(DATA_DIR / "train_articles.csv", dtype={"id": str})
    test_arts = pd.read_csv(DATA_DIR / "test_articles.csv", dtype={"id": str})

    # 80:20 分割を再現して Validation 記事（2,084記事）を特定
    train_chunks = load_chunks(DATA_DIR / "train_chunks.csv")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, val_idx = next(gss.split(train_chunks, train_chunks["label"], groups=train_chunks["id"]))
    sub_train_chunks = train_chunks.iloc[tr_idx].copy()
    val_ids = set(train_chunks.iloc[val_idx]["id"].unique())
    val_arts = train_arts[train_arts["id"].isin(val_ids)].copy()
    print(f"Loaded Articles: Validation={len(val_arts)}, Test={len(test_arts)}")

    # 2. BERT 予測確率CSVの読み込み
    bert_val_preds = pd.read_csv(BERT_DIR / "bert_val_predictions.csv", dtype={"id": str})
    bert_test_preds = pd.read_csv(BERT_DIR / "bert_test_predictions.csv", dtype={"id": str})

    # 3. [対照基準] 80% Sub-train TF-IDF でも同じ Test チャンクの確率を出して評価
    print("\n--- [1/3] 対照基準: TF-IDF (80% Sub-train) の Part 3 テスト評価 ---")
    pipe_80 = build_pipeline((1, 3))
    pipe_80.fit(sub_train_chunks["text"], sub_train_chunks["label"])

    tfidf_test_preds = bert_test_preds[["id", "chunk_index", "start_char", "end_char"]].copy()
    # チャンクテキストを復元して予測
    text_col = next(c for c in ["context", "text", "article", "body"] if c in test_arts.columns)
    art_text_map = dict(zip(test_arts["id"], test_arts[text_col].astype(str)))
    chunk_texts = [
        art_text_map[r.id][int(r.start_char) : int(r.end_char)]
        for r in tfidf_test_preds.itertuples(index=False)
    ]
    tfidf_test_preds["ai_prob"] = pipe_80.predict_proba(chunk_texts)[:, 1]
    res_tfidf_80 = evaluate_articles(test_arts, tfidf_test_preds, threshold=0.4, min_length=100)
    print(res_tfidf_80)

    # 4. [BERT 固定閾値比較] th=0.4, min_length=100 のままモデルだけ BERT に差し替え
    print("\n--- [2/3] 日本語BERT (固定閾値: th=0.4, min_length=100) の Part 3 テスト評価 ---")
    res_bert_fixed = evaluate_articles(test_arts, bert_test_preds, threshold=0.4, min_length=100)
    print(res_bert_fixed)

    # 5. [BERT 最適閾値探索] Validation (2,084記事) で25通りのグリッドサーチを実行
    print("\n--- [3/3] 日本語BERT の Validation グリッドサーチ (25通り) & 最適閾値テスト評価 ---")
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    min_lengths = [0, 50, 100, 150, 200]
    grid_results = []

    for th, ml in itertools.product(thresholds, min_lengths):
        r = evaluate_articles(val_arts, bert_val_preds, threshold=th, min_length=ml)
        grid_results.append(r)
        print(
            f"Val [th={th:.1f}, min_len={ml:3d}] -> "
            f"CharAcc={r['char_acc']:.2f}%, TypeAcc={r['type_acc']:.2f}%, "
            f"DetRate={r['det_rate']:.2f}%, MAE={r['boundary_mae']:.2f}"
        )

    grid_df = pd.DataFrame(grid_results)
    grid_df.to_csv(OUT_DIR / "bert_part3_val_grid.csv", index=False)

    # Validation の Character Accuracy が最大になる最適パラメータを選択（Member 3 と同一基準）
    best_row = grid_df.loc[grid_df["char_acc"].idxmax()]
    best_th = float(best_row["threshold"])
    best_ml = int(best_row["min_length"])
    print(f"\n★ BERT Optimal Parameters on Validation: threshold={best_th}, min_length={best_ml} "
          f"(Val CharAcc={best_row['char_acc']:.2f}%)")

    # 最適パラメータで独立テストセット（2,608記事）を最終評価
    res_bert_tuned = evaluate_articles(test_arts, bert_test_preds, threshold=best_th, min_length=best_ml)

    # 6. 最終サマリー表の表示と保存
    summary_df = pd.DataFrame([
        {"Model": "Char TF-IDF (80% Sub-train / Fixed)", **res_tfidf_80},
        {"Model": "Japanese BERT v3 (80% / Fixed th=0.4)", **res_bert_fixed},
        {"Model": f"Japanese BERT v3 (80% / Tuned th={best_th}, ml={best_ml})", **res_bert_tuned},
    ])
    summary_df.to_csv(OUT_DIR / "part3_bert_vs_tfidf_summary.csv", index=False)

    print("\n================ FINAL PART 3 COMPARISON SUMMARY ================")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()