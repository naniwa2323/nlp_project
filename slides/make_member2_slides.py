"""Build Member 2's presentation: 3 main slides + 5 Q&A defense appendix slides.

Preserves Member 2's Navy/Blue theme, Segoe UI font, and >= 18 pt minimum
font size while providing comprehensive Q&A backup slides for professor questions.

Usage: .venv/bin/python slides/make_member2_slides.py
Output: slides/member2_classifier.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "member2_classifier.pptx"
CM_SLIDE_IMG = ROOT / "slides" / "confusion_matrix_slide.png"
METRICS = json.loads((ROOT / "results" / "classifier_metrics.json").read_text())
VAL = METRICS["validation_results"]
TEST = METRICS["test_metrics"]


def pct(x):
    return f"{x * 100:.2f}"


FONT = "Segoe UI"
NAVY = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x1F, 0x6F, 0xB5)
GRAY = RGBColor(0x33, 0x33, 0x33)
LIGHT = RGBColor(0xE8, 0xF1, 0xFA)
PALE = RGBColor(0xF3, 0xF3, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xB0, 0x30, 0x30)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def style(run, size, bold=False, color=GRAY):
    assert size >= 18, f"Font size must be >= 18 pt, got {size}"
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("ea", "cs"):
        rpr.append(rpr.makeelement(A_NS + tag, {"typeface": FONT}))


def fill_tf(tf, paras, align=None, space_after=4):
    """paras: list of (parts, size, indent_level); parts: list of (text, bold, color|None)."""
    first = True
    for parts, size, level in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        if align is not None:
            p.alignment = align
        for text, bold, color in parts:
            r = p.add_run()
            r.text = text
            style(r, size, bold, color or GRAY)
        if level:
            p._p.get_or_add_pPr().set("marL", str(int(Inches(0.35 * level))))


def add_text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, align=None, space_after=4):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.text_frame.word_wrap = True
    box.text_frame.vertical_anchor = anchor
    fill_tf(box.text_frame, paras, align=align, space_after=space_after)
    return box


def add_box(
    slide, x, y, w, h, paras,
    fill=LIGHT, line=BLUE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=3,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(1.5)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.08)
    fill_tf(tf, paras, align=align, space_after=space_after)
    return shp


def add_arrow(slide, x, y, w=0.36, h=0.38):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = BLUE
    a.line.fill.background()
    return a


def title_bar(slide, text):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tf = bar.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.5)
    fill_tf(tf, [([(text, True, WHITE)], 30, 0)], PP_ALIGN.LEFT)


def H(text, size=22):
    return ([(text, True, BLUE)], size, 0)


def B(parts, level=1, size=18):
    if isinstance(parts, str):
        parts = [(parts, False, None)]
    return ([("•  ", False, BLUE)] + parts, size, level)


def T(text, size=18, bold=False, color=None):
    return ([(text, bold, color)], size, 0)


def table(slide, x, y, rows, col_w, row_h=0.50, highlight_rows=(1,), left_align_col0=False):
    shape = slide.shapes.add_table(
        len(rows), len(rows[0]),
        Inches(x), Inches(y),
        Inches(sum(col_w)), Inches(row_h * len(rows)),
    )
    tbl = shape.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        is_hdr = i == 0
        is_hl = i in highlight_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (left_align_col0 and j == 0 and not is_hdr) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            style(r, 18, is_hdr or is_hl, WHITE if is_hdr else GRAY)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if is_hdr else (LIGHT if is_hl else WHITE)
    return shape


def make_cm_image(path, w_in=4.4, h_in=3.8):
    """Confusion matrix drawn at the exact placed size so fonts stay >= 18 pt."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.family"] = ["Segoe UI", "Helvetica", "DejaVu Sans"]
    cm = np.array(TEST["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(w_in, h_in), layout="constrained")
    im = ax.imshow(cm, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.04)
    cbar.set_ticks([0, 5000, 10000], labels=["0", "5k", "10k"])
    cbar.ax.tick_params(labelsize=18)
    labels = ["Human\n(0)", "AI\n(1)"]
    ax.set_xticks([0, 1], labels, fontsize=18)
    ax.set_yticks([0, 1], labels, fontsize=18)
    ax.set_xlabel("Predicted", fontsize=18)
    ax.set_ylabel("True", fontsize=18)
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=22, fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2 else "#1F2A44",
            )
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ================================================================
# Slide 1 (Main 1): Classifier Design — Parallel Pipeline (TF-IDF & BERT)
# ================================================================
s1 = prs.slides.add_slide(BLANK)
title_bar(s1, "Classifier Design: Pipeline (TF-IDF vs. BERT)")
add_text(
    s1, 0.55, 1.22, 12.2, 0.48,
    [([("Task: ", True, BLUE), ("classify each 100-character chunk as Human (0) or AI (1)", False, None)], 22, 0)],
)

add_box(s1, 0.55, 1.90, 2.25, 3.85, [
    T("1. Input", 20, True, BLUE),
    T("100-char", 18),
    T("Japanese", 18),
    T("news chunk", 18),
    T("「今日は晴れ…」", 18),
])

add_arrow(s1, 2.86, 2.62, 0.34, 0.36)
add_box(s1, 3.26, 1.90, 3.45, 1.80, [
    T("2a. Char TF-IDF", 20, True, BLUE),
    T('analyzer="char", 1–3 ngram', 18),
    T("Top 50k, sublinear TF", 18),
])
add_arrow(s1, 6.77, 2.62, 0.34, 0.36)
add_box(s1, 7.17, 1.90, 3.05, 1.80, [
    T("3a. LogReg", 20, True, BLUE),
    T("P(AI) = σ(w·x + b)", 18),
    T("Balanced weights", 18),
])
add_arrow(s1, 10.28, 2.62, 0.34, 0.36)

add_arrow(s1, 2.86, 4.67, 0.34, 0.36)
add_box(s1, 3.26, 3.95, 3.45, 1.80, [
    T("2b. Subword Tokenizer", 20, True, NAVY),
    T("MeCab + WordPiece", 18),
    T("tohoku-nlp BERT v3", 18),
], fill=PALE, line=NAVY)
add_arrow(s1, 6.77, 4.67, 0.34, 0.36)
add_box(s1, 7.17, 3.95, 3.05, 1.80, [
    T("3b. BERT-base", 20, True, NAVY),
    T("12-layer Self-Attention", 18),
    T("Linear + Softmax", 18),
], fill=PALE, line=NAVY)
add_arrow(s1, 10.28, 4.67, 0.34, 0.36)

add_box(s1, 10.68, 1.90, 2.10, 3.85, [
    T("4. Output", 20, True, BLUE),
    T("P(AI) ∈ [0, 1]", 18, True),
    T("0 = Human", 18),
    T("1 = AI", 18),
])

add_text(s1, 0.55, 5.95, 12.23, 1.15, [
    ([("Same Input / Output interface: ", True, BLUE),
      ("both models output chunk-level P(AI) for downstream boundary detection.", False, None)], 18, 0),
    ([("Baseline: ", True, None), ("single scikit-learn Pipeline (max_iter=1000, seed=42)   |   ", False, None),
      ("BERT v3: ", True, None), ("2 epochs, weighted loss.", False, None)], 18, 0),
])


# ================================================================
# Slide 2 (Main 2): Experimental Setup (Controlled 80% Sub-train)
# ================================================================
s2 = prs.slides.add_slide(BLANK)
title_bar(s2, "Experimental Setup")
add_box(s2, 0.6, 1.35, 3.0, 2.45, [T("Training chunks", 20, True, BLUE), T("100,519", 20)])
add_arrow(s2, 3.7, 2.38, 0.5, 0.38)
add_box(s2, 4.3, 1.35, 4.6, 1.12, [T("Sub-train (80%)", 20, True, BLUE), T("80,137 chunks (8,332 articles)", 18)])
add_box(s2, 4.3, 2.68, 4.6, 1.12, [T("Validation (20%)", 20, True, BLUE), T("20,382 chunks (2,084 articles)", 18)])
add_box(s2, 9.5, 1.35, 3.3, 2.45, [T("Test", 20, True, GRAY), T("24,839 chunks", 18), T("Untouched until the end", 18)], fill=PALE, line=GRAY)

add_text(s2, 0.6, 4.05, 12.2, 3.15, [
    H("Controlled Comparison Setup"),
    B([("Split by Article ID (80:20): ", True, None),
       ("chunks overlap by 50 chars; random split would cause data leakage.", False, None)], size=19),
    B([("Fair Comparison: ", True, None),
       ("both Char TF-IDF and Japanese BERT v3 are trained on the same 80% Sub-train.", False, None)], size=19),
    B([("TF-IDF Tuning: ", True, None),
       ("ngram_range ∈ {(1, 3), (2, 4), (2, 5), (3, 6)}, selected by validation AI F1.", False, None)], size=19),
    B([("BERT Training: ", True, None),
       ("tohoku-nlp/bert-base-japanese-v3, 2 epochs, weighted loss (T4 GPU ~12 min).", False, None)], size=19),
])


# ================================================================
# Slide 3 (Main 3): Results — Tuning Summary & Controlled Comparison (Plan A)
# ================================================================
s3 = prs.slides.add_slide(BLANK)
title_bar(s3, "Results: Tuning & Model Comparison")

add_box(s3, 0.6, 1.28, 12.13, 0.72, [([
    ("TF-IDF Validation: ", True, BLUE),
    ("ngram_range=(1, 3) was best — ", False, None),
    (f"{pct(VAL['1_3']['ai_f1'])}% AI F1 ", True, NAVY),
    ("(full table & confusion matrix in Appendix).", False, None),
], 18, 0)], align=PP_ALIGN.LEFT)

add_text(s3, 0.6, 2.15, 12.13, 0.45, [H("Controlled Comparison on Test Set (24,839 unseen chunks)")])
table(
    s3, 0.6, 2.68,
    [
        ["Model (Train Split)", "Acc (%)", "AI F1 (%)", "Macro F1", "CPU / art.", "Size"],
        ["Char TF-IDF (80% Sub-train)", "88.47", "89.64", "88.32%", "0.61 ms", "2.1 MB"],
        ["Japanese BERT v3 (80%)", "93.96", "94.70", "93.84%", "9,040.9 ms", "~440 MB"],
        ["Ref: Char TF-IDF (100% Full)", "89.24", "90.37", "89.09%", "0.61 ms", "2.1 MB"],
    ],
    col_w=[4.33, 1.45, 1.60, 1.60, 1.90, 1.25],
    row_h=0.60,
    highlight_rows=(2,),
    left_align_col0=True,
)

add_box(s3, 0.6, 5.35, 12.13, 1.75, [
    ([("Takeaway: ", True, BLUE),
      ("Japanese BERT v3 boosts AI F1 to ", False, None),
      ("94.70% (+5.06 pt)", True, NAVY),
      (" and Accuracy to ", False, None),
      ("93.96% (+5.49 pt)", True, NAVY),
      (" via pre-trained language knowledge and Self-Attention.", False, None)], 19, 0),
    ([("Trade-off: ", True, RED),
      ("BERT takes ", False, None),
      ("9,040.9 ms/article on CPU (~14,800x slower)", True, RED),
      (" than TF-IDF's ", False, None),
      ("0.61 ms", True, BLUE),
      (" and is ~200x larger (~440 MB vs. 2.1 MB).", False, None)], 19, 0),
], align=PP_ALIGN.LEFT, space_after=6)


# ================================================================
# Slide 4 (Appendix Q&A 1): Model Architecture, Parameters & Compute Cost
# ================================================================
s4 = prs.slides.add_slide(BLANK)
title_bar(s4, "Appendix (Q&A 1): Architecture, Parameters & Cost")

add_text(s4, 0.6, 1.22, 12.13, 0.45, [H("Side-by-Side Specification: Char TF-IDF + LogReg vs. Japanese BERT v3")])
table(
    s4, 0.6, 1.75,
    [
        ["Specification", "Char TF-IDF + LogReg", "Japanese BERT v3 (base)"],
        ["Architecture", "Linear classifier (1 layer, L2 C=1.0)", "12-layer Transformer (768 dim, 12 heads)"],
        ["Tokenization / Vocab", "Char 1–3 n-grams (50,000 features)", "MeCab UniDic + WordPiece (32,768 vocab)"],
        ["Learnable Parameters", "50,001 (50k weights + 1 bias)", "~111,000,000 (~2,200x more)"],
        ["Model File Size", "2.1 MB", "~440 MB (~200x larger)"],
        ["Training Time", "< 1 min (laptop CPU)", "~12 min (T4 GPU, 2 epochs, weighted loss)"],
        ["Inference Speed", "0.61 ms / art. (CPU)", "9,040.9 ms / art. (CPU) | 31.7s / 24.8k (T4)"],
    ],
    col_w=[3.13, 4.30, 4.70],
    row_h=0.63,
    highlight_rows=(3, 6),
    left_align_col0=True,
)

add_box(s4, 0.6, 6.32, 12.13, 0.85, [([
    ("Q&A Key Point: ", True, BLUE),
    ("BERT has ~2,200x more parameters (~111M vs. 50,001), enabling contextual understanding at the cost of GPU requirement.", False, None),
], 18, 0)], align=PP_ALIGN.LEFT)


# ================================================================
# Slide 5 (Appendix Q&A 2): Detailed n-gram Tuning & Confusion Matrix
# ================================================================
s5 = prs.slides.add_slide(BLANK)
title_bar(s5, "Appendix (Q&A 2): n-gram Tuning & Confusion Matrix")

rows = [["ngram_range", "AI F1 (%)", "Macro F1 (%)", "Acc. (%)"]]
for key, name in [("1_3", "(1, 3) Best"), ("2_4", "(2, 4)"), ("2_5", "(2, 5)"), ("3_6", "(3, 6)")]:
    v = VAL[key]
    rows.append([name, pct(v["ai_f1"]), pct(v["macro_f1"]), pct(v["accuracy"])])

add_text(s5, 0.6, 1.25, 7.3, 0.45, [H("TF-IDF Validation (20,382 chunks)")])
table(s5, 0.6, 1.78, rows, [2.2, 1.65, 1.85, 1.6], row_h=0.48, highlight_rows=(1,))

add_text(s5, 0.6, 4.35, 7.4, 2.75, [
    H("Per-Class Test Metrics (24,839 chunks)"),
    B([("BERT v3 (80%): ", True, NAVY),
       ("AI P 93.35%, R 96.09%, F1 94.70%", False, None)], size=18),
    B("Human F1 92.97%, Macro F1 93.84%", level=2, size=18),
    B([("TF-IDF (100% Full): ", True, BLUE),
       ("AI P 90.93%, R 89.81%, F1 90.37%", False, None)], size=18),
    B("Human F1 87.82%, Macro F1 89.09%", level=2, size=18),
])

make_cm_image(CM_SLIDE_IMG)
s5.shapes.add_picture(str(CM_SLIDE_IMG), Inches(8.35), Inches(1.55), width=Inches(4.4))
add_text(s5, 8.35, 5.45, 4.4, 0.85, [
    T("Confusion matrix", 18, True, NAVY),
    T("(TF-IDF 100% Full, test set)", 18),
], align=PP_ALIGN.CENTER)


# ================================================================
# Slide 6 (Appendix Q&A 3): Parameters & Qualitative Error Examples
# ================================================================
s6 = prs.slides.add_slide(BLANK)
title_bar(s6, "Appendix (Q&A 3): Parameters & Error Examples")
add_text(s6, 0.6, 1.22, 12.1, 2.45, [
    H("Why these Char TF-IDF + LogReg settings?"),
    B([('analyzer="char"', True, None), (": no Japanese tokenization errors, captures style", False, None)], size=18),
    B([("ngram_range=(1, 3)", True, None), (": 1-char punctuation + 2–3 char particle patterns", False, None)], size=18),
    B([("sublinear_tf=True", True, None), (": 1 + log(tf) damps repeated characters; ", False, None),
       ("max_features=50000", True, None), (": curbs overfitting", False, None)], size=18),
    B([('class_weight="balanced"', True, None), (": weights inverse to class frequency", False, None)], size=18),
])

add_text(s6, 0.6, 3.80, 12.1, 0.45, [H("Most Confident TF-IDF Errors — Evaluated by BERT v3")])
add_box(s6, 0.6, 4.35, 5.95, 2.85, [
    T("False Positive (True = Human)", 19, True, RED),
    T("TF-IDF P(AI)=0.99  →  BERT P(AI)=0.97", 18, True, NAVY),
    T("「…アイルランドの暴力団は「アイルランド馬の虐待事件」を起こし…」", 18),
    T("Phrase repetition misleads even BERT in a 100-char window.", 18),
], fill=WHITE, line=RED, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)

add_box(s6, 6.75, 4.35, 5.95, 2.85, [
    T("False Negative (True = AI)", 19, True, RED),
    T("TF-IDF P(AI)=0.01  →  BERT P(AI)=0.0003", 18, True, NAVY),
    T("「朝日新聞によると、午後5時15分ごろ、千葉県長生郡一宮町…」", 18),
    T("Short factual news templates are hard to distinguish locally.", 18),
], fill=WHITE, line=RED, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)


# ================================================================
# Slide 7 (Appendix Q&A 4): Downstream Impact on Boundary Detection
# ================================================================
s7 = prs.slides.add_slide(BLANK)
title_bar(s7, "Appendix (Q&A 4): Downstream Boundary Impact")

add_text(s7, 0.6, 1.25, 12.13, 0.45, [H("Independent Test Set (2,608 articles / 937 mixed, 80% Sub-train)")])
table(
    s7, 0.6, 1.80,
    [
        ["Model & Post-processing Setting", "Char Acc", "3-Class Acc", "Det. Rate", "Boundary MAE"],
        ["Char TF-IDF (th=0.4, min_len=100)", "88.86%", "77.11%", "70.97% (665)", "93.29 chars"],
        ["BERT v3 (Fixed th=0.4, uncalibrated)", "92.20%", "85.08%", "69.26% (649)", "92.33 chars"],
        ["BERT v3 (Tuned th=0.5, min_len=100)", "92.95%", "86.58%", "74.81% (701)", "79.67 chars"],
    ],
    col_w=[4.73, 1.65, 1.75, 2.00, 2.00],
    row_h=0.65,
    highlight_rows=(3,),
    left_align_col0=True,
)

add_box(s7, 0.6, 4.70, 12.13, 2.40, [
    ([("Q&A Key Findings (Grid Search on 2,084 Val articles: 25 combinations):", True, BLUE)], 19, 0),
    ([("1. Threshold Re-tuning is Essential: ", True, RED),
      ("BERT's high recall (96.09%) causes AI over-prediction at th=0.4 (det. rate drops 70.97% → 69.26%). Re-tuning to ", False, None),
      ("th=0.5", True, NAVY), (" restores boundary separation.", False, None)], 18, 0),
    ([("2. Downstream Gain: ", True, BLUE),
      ("Tuned BERT improves 3-Class Acc by ", False, None), ("+9.47 pt (86.58%)", True, NAVY),
      (", Det. Rate by ", False, None), ("+3.84 pt (74.81%)", True, NAVY),
      (", and reduces Boundary MAE by ", False, None), ("-13.62 chars (79.67 chars)", True, NAVY), (".", False, None)], 18, 0),
], align=PP_ALIGN.LEFT, space_after=6)


# ================================================================
# Slide 8 (Appendix Q&A 5): Insights, Bottlenecks & Future Work
# ================================================================
s8 = prs.slides.add_slide(BLANK)
title_bar(s8, "Appendix (Q&A 5): Insights, Bottlenecks & Future Work")
add_text(s8, 0.6, 1.25, 12.13, 5.95, [
    H("1. Why Char TF-IDF for the Production Web App?"),
    B("BERT proves higher accuracy (+5.06 pt F1, -13.62 chars MAE), but takes 9.04 s/article on CPU.", size=19),
    B("TF-IDF runs in 0.61 ms/article (<1 ms) with 2.1 MB footprint → ideal for real-time CPU demo.", size=19),
    H("2. True Bottleneck: Window Spatial Resolution (W=100, S=50)"),
    B("Even at 94.70% chunk F1, ~80-char MAE remains due to 50-char stride quantization.", size=19),
    B("100-char local windows lack document context (identical Val scores at min_len=0 and 50).", size=19),
    H("3. Future Work"),
    B([("Move from fixed windows to ", False, None),
       ("Token-Level Sequence Labeling", True, BLUE), (" over full articles.", False, None)], size=19),
    B("Evaluate cross-model generalization on modern LLMs (GPT-4, Claude, Gemini).", size=19),
])

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print("saved", OUT)
