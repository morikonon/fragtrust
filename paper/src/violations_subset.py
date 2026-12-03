"""Table 2 of the paper: the rows of paper/tables/violations.csv for seed 0 of each model and ByteResNet.

All 11 runs stay in violations.md; the text gives their ranges. Usage: python violations_subset.py
"""
from pathlib import Path

import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "tables"
KEEP = ["LightGBM s0", "CNN-M s0", "Transformer s0", "ByteResNet (pretrained)"]


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    df = pd.read_csv(TABLES / "violations.csv", dtype=str)
    df = df[df["Model"].isin(KEEP)].copy()
    df["Model"] = df["Model"].str.replace(" s0", "", regex=False)
    df.to_csv(TABLES / "violations_s0.csv", index=False)
    (TABLES / "violations_s0.md").write_text(to_markdown(df))
    print(len(df), "rows ->", TABLES / "violations_s0.md")
