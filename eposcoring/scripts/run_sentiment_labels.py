"""
Sentiment-classify validation sentences and append a numeric label column.

Our convention (mirrors label_data() in eval_lda_validation.py):
    0 = negative  (neg_target)
    1 = positive  (pos_target)
    2 = neutral   (nuisance)

Edit the Config block below, then run:
    python eposcoring/scripts/run_sentiment_labels.py
"""

from pathlib import Path
import pandas as pd
from transformers import pipeline

# --- Config ---
CSV_PATH    = ""                # required — path to validation CSV
MODEL_ID    = "mrm8488/ModernBERT-base-ft-financial-news-sentiment-analysis"
MODEL_ALIAS = "mrm8488_b_sa"   # column written: label_<MODEL_ALIAS>
DEVICE      = 0                 # -1 for CPU
BATCH_SIZE  = 32
OUT_PATH    = None              # None → <stem>_sa_<alias>.csv next to input
LABEL_MAP   = {0: 0, 1: 2, 2: 1}  # model raw → our convention; adjust after probe check

_OUR_CONVENTION = {0: "negative", 1: "positive", 2: "neutral"}

_PROBES = [
    ("Earnings beat expectations by a wide margin.",              "expected: 1 (positive)"),
    ("Profits surged to a record high on strong demand.",         "expected: 1 (positive)"),
    ("The company reported a significant loss this quarter.",     "expected: 0 (negative)"),
    ("Write-downs and restructuring charges eroded the balance sheet.", "expected: 0 (negative)"),
    ("Revenue came in line with analyst estimates.",              "expected: 2 (neutral)"),
    ("The firm maintained its full-year guidance unchanged.",     "expected: 2 (neutral)"),
]


def run(csv_path, model_id, model_alias, device, batch_size, out_path, label_map):
    if not csv_path:
        raise ValueError("CSV_PATH is empty — set it in the Config block.")

    df = pd.read_csv(csv_path)

    clf = pipeline("text-classification", model=model_id, device=device)

    print("Our convention:", _OUR_CONVENTION)
    print("LABEL_MAP     :", label_map)
    print("Probe check:")
    probe_results = clf([s for s, _ in _PROBES])
    for (sentence, hint), result in zip(_PROBES, probe_results):
        mapped = label_map.get(result["label"], -1)
        print(f"  [{hint}]  model={result['label']}  mapped={mapped}  \"{sentence}\"")
    answer = input("Labels look correct? [okay/false]: ").strip().lower()
    if answer != "okay":
        raise SystemExit("Aborted — adjust LABEL_MAP in the Config block and re-run.")

    results = clf(df["sentence"].tolist(), batch_size=batch_size)

    col = "label_" + model_alias
    df[col] = [label_map.get(r["label"], -1) for r in results]

    if out_path is None:
        p = Path(csv_path)
        out_path = p.with_name(p.stem + f"_sa_{model_alias}" + p.suffix)

    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows → {out_path}  (column: {col})")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", default=CSV_PATH)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-alias", default=MODEL_ALIAS)
    parser.add_argument("--device", type=int, default=DEVICE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--out-path", default=OUT_PATH)
    args = parser.parse_args()

    run(args.csv_path, args.model_id, args.model_alias,
        args.device, args.batch_size, args.out_path, LABEL_MAP)
