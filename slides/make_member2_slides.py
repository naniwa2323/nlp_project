"""Build Member 2's presentation: 3 main slides + 2 Q&A appendix slides.

Usage: .venv/bin/python slides/make_member2_slides.py
Output: slides/member2_classifier.pptx
Rules: every run uses Segoe UI, minimum font size 18 pt.
All numbers are read from results/classifier_metrics.json (2-decimal percentages everywhere).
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
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("ea", "cs"):
        rpr.append(rpr.makeelement(A_NS + tag, {"typeface": FONT}))


def fill_tf(tf, paras, align=None):
    """paras: list of (parts, size, indent_level); parts: list of (text, bold, color|None)."""
    first = True
    for parts, size, level in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(4)
        if align is not None:
            p.alignment = align
        for text, bold, color in parts:
            r = p.add_run()
            r.text = text
            style(r, size, bold, color or GRAY)
        if level:
            p._p.get_or_add_pPr().set("marL", str(int(Inches(0.4 * level))))


def add_text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.text_frame.word_wrap = True
    box.text_frame.vertical_anchor = anchor
    fill_tf(box.text_frame, paras)
    return box


def add_box(slide, x, y, w, h, paras, fill=LIGHT, line=BLUE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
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
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.1))
    fill_tf(tf, paras, align)
    return shp


def add_arrow(slide, x, y, w=0.35, h=0.4):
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


def H(text):
    return ([(text, True, BLUE)], 22, 0)


def B(parts, level=1, size=20):
    if isinstance(parts, str):
        parts = [(parts, False, None)]
    return ([("•  ", False, BLUE)] + parts, size, level)


def T(text, size=18, bold=False, color=None):
    return ([(text, bold, color)], size, 0)


def table(slide, x, y, rows, col_w, row_h=0.4):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * len(rows)))
    tbl = shape.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            style(r, 18, i in (0, 1), WHITE if i == 0 else GRAY)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i == 1 else WHITE)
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
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=22, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "#1F2A44")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ================================================================ Slide 1: pipeline
s1 = prs.slides.add_slide(BLANK)
title_bar(s1, "Classifier Design: Pipeline")
add_text(s1, 0.6, 1.25, 12.1, 0.5, [([("Task: ", True, BLUE), ("classify each 100-character chunk as Human (0) or AI (1)", False, None)], 22, 0)])
BW, GAP, BY, BH = 2.75, 0.4, 1.95, 3.2
xs = [0.6 + i * (BW + GAP) for i in range(4)]
boxes = [
    [T("1. Input", 20, True, BLUE), T("100-char Japanese news chunk"), T("「今日は晴れ…」")],
    [T("2. TF-IDF", 20, True, BLUE), T('analyzer="char"', bold=True), T("1–3 char n-grams"), T("今, 今日, 今日は"),
     T("Sublinear TF"), T("Top 50,000 features")],
    [T("3. LogReg", 20, True, BLUE), T("P(AI) = σ(w·x + b)"), T("Balanced class weights")],
    [T("4. Output", 20, True, BLUE), T("P(AI) ∈ [0, 1]"), T("0 = Human"), T("1 = AI")],
]
for x, paras in zip(xs, boxes):
    add_box(s1, x, BY, BW, BH, paras)
for x in xs[:3]:
    add_arrow(s1, x + BW + 0.03, BY + BH / 2 - 0.2)
add_text(s1, 0.6, 5.35, 12.1, 0.5, [T("One scikit-learn Pipeline: same preprocessing in training and inference", 20, True, None)])
add_text(s1, 0.6, 5.95, 12.1, 0.5, [T("Fixed settings: max_iter=1000, random_state=42", 20)])

# ================================================================ Slide 2: setup
s2 = prs.slides.add_slide(BLANK)
title_bar(s2, "Experimental Setup")
add_box(s2, 0.6, 1.4, 3.0, 2.5, [T("Training chunks", 20, True, BLUE), T("100,519")])
add_arrow(s2, 3.7, 2.45, 0.5, 0.4)
add_box(s2, 4.3, 1.4, 4.6, 1.15, [T("Sub-train", 20, True, BLUE), T("80,137 chunks (8,332 articles)")])
add_box(s2, 4.3, 2.75, 4.6, 1.15, [T("Validation", 20, True, BLUE), T("20,382 chunks (2,084 articles)")])
add_box(s2, 9.5, 1.4, 3.3, 2.5, [T("Test", 20, True, GRAY), T("24,839 chunks"), T("Untouched until the end")], fill=PALE, line=GRAY)
add_text(s2, 0.6, 4.2, 12.1, 2.9, [
    H("Experiment"),
    B([("Split by Article ID ", True, None), ("(80:20): chunks overlap by 50 chars, a random split would leak", False, None)]),
    B([("Candidates: ", True, None), ("ngram_range ∈ {(1, 3), (2, 4), (2, 5), (3, 6)}", False, None)]),
    B([("Fixed: ", True, None), ("char TF-IDF, 50,000 features, sublinear TF, balanced LogReg", False, None)]),
    B([("Selection metric: ", True, None), ("F1-score of the AI class on validation", False, None)]),
])

# ================================================================ Slide 3: results
s3 = prs.slides.add_slide(BLANK)
title_bar(s3, "Results: n-gram Tuning & Test Evaluation")
FW, FG, FY, FH = 3.7, 0.5, 1.25, 0.5
labels = ["1. Validation: tune n-gram", "2. Retrain on all train data", "3. Test on unseen chunks"]
for i, lab in enumerate(labels):
    fx = 0.6 + i * (FW + FG)
    add_box(s3, fx, FY, FW, FH, [T(lab, 18, True, NAVY)])
    if i < 2:
        add_arrow(s3, fx + FW + 0.07, FY + 0.05, 0.36, 0.4)

rows = [["ngram_range", "AI F1 (%)", "Macro F1 (%)", "Acc. (%)"]]
for key, name in [("1_3", "(1, 3)  Best"), ("2_4", "(2, 4)"), ("2_5", "(2, 5)"), ("3_6", "(3, 6)")]:
    v = VAL[key]
    rows.append([name, pct(v["ai_f1"]), pct(v["macro_f1"]), pct(v["accuracy"])])
add_text(s3, 0.6, 1.85, 7.3, 0.45, [H("Validation")])
table(s3, 0.6, 2.3, rows, [2.3, 1.6, 1.7, 1.7])
add_text(s3, 0.6, 4.4, 7.4, 1.9, [
    H("Test (24,839 unseen chunks)"),
    B([("Accuracy: ", False, None), (pct(TEST["accuracy"]) + "%", True, BLUE)]),
    B([("AI F1: ", False, None), (pct(TEST["ai_class"]["f1_score"]) + "%", True, BLUE),
       (f"  (P {pct(TEST['ai_class']['precision'])}, R {pct(TEST['ai_class']['recall'])})", False, None)]),
    B([("Human F1: ", False, None), (pct(TEST["human_class"]["f1_score"]) + "%", True, None),
       ("   Macro F1: ", False, None), (pct(TEST["macro_avg"]["f1_score"]) + "%", True, None)]),
])
make_cm_image(CM_SLIDE_IMG)
s3.shapes.add_picture(str(CM_SLIDE_IMG), Inches(8.4), Inches(1.85), width=Inches(4.4))
add_text(s3, 8.4, 5.7, 4.4, 0.45, [T("Confusion matrix (test set)")])
best, val_f1, test_f1 = VAL["1_3"]["ai_f1"], VAL["1_3"]["ai_f1"], TEST["ai_class"]["f1_score"]
add_box(s3, 0.6, 6.4, 12.1, 0.85, [([
    ("Takeaway: ", True, BLUE),
    (f"short n-grams (1–3) worked best. Test F1 ({pct(test_f1)}%) is close to validation F1 ({pct(val_f1)}%), "
     "so the choice generalizes.", False, None)], 18, 0)], align=PP_ALIGN.LEFT)

# ================================================================ Slide 4: appendix params + errors
s4 = prs.slides.add_slide(BLANK)
title_bar(s4, "Appendix: Parameters & Error Examples")
add_text(s4, 0.6, 1.2, 12.1, 2.5, [
    H("Why these settings?"),
    B([('analyzer="char"', True, None), (": no Japanese tokenization errors, captures style", False, None)], size=18),
    B([("ngram_range=(1, 3)", True, None), (": 1-char punctuation + 2–3 char particle patterns", False, None)], size=18),
    B([("sublinear_tf=True", True, None), (": 1 + log(tf) damps repeated characters", False, None)], size=18),
    B([("max_features=50000", True, None), (": keep top 50k n-grams, less overfitting", False, None)], size=18),
    B([('class_weight="balanced"', True, None), (": weights inverse to class frequency", False, None)], size=18),
])
add_text(s4, 0.6, 3.75, 12.1, 0.5, [H("Most Confident Errors on Test Set (FP / FN)")])
add_box(s4, 0.6, 4.3, 5.95, 2.9, [
    T("False Positive: Human → AI", 20, True, RED),
    T("P(AI) = 0.99", 18, True),
    T("「…アイルランドの暴力団は「アイルランド馬の虐待事件」を起こし、馬を虐待する権利侵害が…」"),
    T("Repeated phrases look like GPT-2 output"),
], fill=WHITE, line=RED, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
add_box(s4, 6.75, 4.3, 5.95, 2.9, [
    T("False Negative: AI → Human", 20, True, RED),
    T("P(AI) = 0.01", 18, True),
    T("「朝日新聞によると、午後5時15分ごろ、千葉県長生郡一宮町上石見（かみいわみ）の沖合40m付近で…」"),
    T("Standard news template (agency, time, place)"),
], fill=WHITE, line=RED, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)

# ================================================================ Slide 5: appendix limits
s5 = prs.slides.add_slide(BLANK)
title_bar(s5, "Appendix: Why Not Transformers? Limitations")
add_text(s5, 0.6, 1.3, 12.1, 5.9, [
    H("Why not BERT / Transformers?"),
    B("Goal: a fast, transparent baseline; trains on a laptop CPU in minutes"),
    B("Fine-tuning on 100k+ chunks needs a GPU; not tried (future work)"),
    B("Linear model: n-gram features are easy to inspect"),
    H("Limitations"),
    B("Data is from Japanese GPT-2 only; not tested on modern LLMs (e.g. ChatGPT)"),
    B("Char n-grams learn surface patterns that may not transfer to other LLMs"),
    B("A single 100-char chunk has little context; some errors are expected"),
    H("Future work"),
    B("Fine-tune a Japanese BERT; evaluate on text from newer LLMs"),
])

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print("saved", OUT)
