import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

# SETTINGS

DATA_DIR = "data"
OUTPUT_DIR = Path("analysis_output")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_SIZE = 100
RANDOM_SEED = 0
CUTOFF = pd.Timestamp("2025-06-01", tz="UTC")


# LOAD DATA

files = sorted(glob.glob(f"{DATA_DIR}/**/*.csv", recursive=True))

if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

frames = []

for filename in files:
    path = Path(filename)
    data = pd.read_csv(path, low_memory=False)
    data.columns = data.columns.str.strip()

    name = path.name.lower()

    if "lincoln land community college" in name:
        institution = "Lincoln Land Community College"
    elif "joliet junior college" in name:
        institution = "Joliet Junior College"
    else:
        raise ValueError(f"Unknown institution: {path.name}")

    data["Institution"] = institution
    frames.append(data)

df = pd.concat(frames, ignore_index=True)

required = [
    "Search Time",
    "Reason",
    "Case #",
    "License Plate",
    "Filters",
    "Text Prompt",
    "Moderation",
    "Name",
    "Org Name",
    "Total Networks Searched",
    "Search Type",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

print(f"Loaded {len(files)} CSV files and {len(df):,} searches.")
print(df["Institution"].value_counts())


# CLEAN AND CLASSIFY REASONS

df["Date"] = pd.to_datetime(
    df["Search Time"], errors="coerce", utc=True, format="mixed"
)

df["Month"] = df["Date"].dt.strftime("%Y-%m")

df["Reason Clean"] = (
    df["Reason"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

df["Reason Length"] = df["Reason Clean"].str.len()

JUNK = {
    "idk",
    "tbd",
    "lol",
    "lmao",
    "haha",
    "hehe",
    "blah",
    "test",
    "n/a",
    "na",
    "none",
}

GENERIC = {
    "inv",
    "invest",
    "investigation",
    "investigating",
    "sus",
    "suspect",
    "suspicious",
    "other",
}


def classify_reason(reason):
    if not reason:
        return "blank"

    if re.fullmatch(r"[\d\s\-/]+", reason):
        return "id_like"

    if len(reason) >= 5 and re.search(r"\d{2,}", reason):
        return "id_like"

    if (
        len(reason) < 3
        or reason in JUNK
        or (len(reason) >= 5 and not re.search(r"[aeiou]", reason))
    ):
        return "junk"

    if reason in GENERIC:
        return "generic"

    return "specific"


print("Classifying unique reasons...", flush=True)

unique_reasons = df["Reason Clean"].unique()

reason_lookup = {reason: classify_reason(reason) for reason in unique_reasons}

df["Reason Tier"] = df["Reason Clean"].map(reason_lookup)

print(
    f"Classified {len(unique_reasons):,} unique reasons "
    f"across {len(df):,} searches.",
    flush=True,
)

print("\nReason categories (%):")
print((df["Reason Tier"].value_counts(normalize=True) * 100).round(2))


# FIELD COMPLETENESS


def is_missing(series):
    text = series.astype("string").str.strip().str.lower()
    return series.isna() | text.isin(["", "nan", "none", "<na>"])


fields = [
    "Reason",
    "Case #",
    "License Plate",
    "Filters",
    "Text Prompt",
    "Moderation",
    "Name",
    "Org Name",
    "Total Networks Searched",
    "Search Type",
]

completeness = pd.DataFrame(
    {
        "Field": fields,
        "Missing Count": [is_missing(df[c]).sum() for c in fields],
        "Missing (%)": [is_missing(df[c]).mean() * 100 for c in fields],
    }
)

completeness["Filled (%)"] = 100 - completeness["Missing (%)"]

completeness.to_csv(OUTPUT_DIR / "field_completeness.csv", index=False)


# INSTITUTION STATS

institution_stats = []

for institution, group in df.groupby("Institution"):
    dates = group["Date"].dropna()

    institution_stats.append(
        {
            "Institution": institution,
            "Searches": len(group),
            "First Date": dates.min(),
            "Last Date": dates.max(),
            "Reason Missing (%)": is_missing(group["Reason"]).mean() * 100,
            "Case Number Missing (%)": is_missing(group["Case #"]).mean() * 100,
        }
    )

pd.DataFrame(institution_stats).to_csv(
    OUTPUT_DIR / "institution_statistics.csv", index=False
)


# MONTH TRENDS

dated = df.dropna(subset=["Date"]).copy()

monthly = (
    dated.groupby("Month")
    .agg(
        Searches=("Month", "size"),
        Mean_Reason_Length=("Reason Length", "mean"),
        Median_Reason_Length=("Reason Length", "median"),
        Reason_Missing_Pct=("Reason", lambda x: is_missing(x).mean() * 100),
        Case_Number_Missing_Pct=("Case #", lambda x: is_missing(x).mean() * 100),
    )
    .reset_index()
)

monthly.to_csv(OUTPUT_DIR / "monthly_statistics.csv", index=False)

monthly_tiers = (
    pd.crosstab(
        dated["Month"],
        dated["Reason Tier"],
        normalize="index",
    )
    * 100
)

monthly_tiers.to_csv(OUTPUT_DIR / "monthly_reason_tiers.csv")


# BY JUNE 2025

dated["Period"] = np.where(
    dated["Date"] >= CUTOFF,
    "from_jun2025",
    "before_jun2025",
)

period_tiers = (
    pd.crosstab(
        dated["Period"],
        dated["Reason Tier"],
        normalize="index",
    )
    * 100
)

period_tiers.to_csv(OUTPUT_DIR / "period_reason_tiers.csv")

period_completeness = dated.groupby("Period").agg(
    Searches=("Period", "size"),
    Reason_Filled_Pct=("Reason", lambda x: (~is_missing(x)).mean() * 100),
    Case_Number_Filled_Pct=("Case #", lambda x: (~is_missing(x)).mean() * 100),
)

period_completeness.to_csv(OUTPUT_DIR / "period_completeness.csv")


# LENGTHS

df.loc[df["Reason Tier"] != "blank", "Reason Length"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).to_csv(OUTPUT_DIR / "reason_length_summary.csv")

df.groupby("Reason Tier")["Reason Length"].describe().to_csv(
    OUTPUT_DIR / "reason_length_by_tier.csv"
)


# SEARCH PATTERNS

search_type_tiers = (
    pd.crosstab(
        df["Search Type"].fillna("(missing)"),
        df["Reason Tier"],
        normalize="index",
    )
    * 100
)

search_type_tiers.to_csv(OUTPUT_DIR / "search_type_reason_tiers.csv")

df["Total Networks Searched"] = pd.to_numeric(
    df["Total Networks Searched"], errors="coerce"
)

df["Total Networks Searched"].describe(percentiles=[0.50, 0.90, 0.99]).to_csv(
    OUTPUT_DIR / "network_summary.csv"
)


# ORG REASONS

nonblank = df.loc[df["Reason Clean"] != "", "Reason Clean"]
reason_counts = nonblank.value_counts()

concentration = pd.Series(
    {
        "Distinct nonblank reasons": nonblank.nunique(),
        "Top 10 reason share (%)": (
            reason_counts.head(10).sum() / max(len(nonblank), 1) * 100
        ),
        "Top 10 organization share (%)": (
            df["Org Name"].value_counts().head(10).sum() / max(len(df), 1) * 100
        ),
    }
)

concentration.to_csv(OUTPUT_DIR / "concentration_summary.csv")


# GET SAMPLES


def export_sample(tier, filename):
    candidates = (
        df.loc[df["Reason Tier"] == tier]
        .groupby("Reason Clean")
        .agg(
            Frequency=("Reason Clean", "size"),
            Reason_Length=("Reason Length", "first"),
        )
        .reset_index()
        .rename(columns={"Reason Clean": "Reason"})
    )

    sample = candidates.sample(
        n=min(SAMPLE_SIZE, len(candidates)),
        random_state=RANDOM_SEED,
    )

    sample.insert(0, "Annotation ID", range(1, len(sample) + 1))

    sample.to_csv(OUTPUT_DIR / filename, index=False)

    print(
        f"{tier}: {len(sample)} unique reasons sampled "
        f"from {len(candidates)} available."
    )


export_sample("junk", "low_tier_annotation.csv")
export_sample("specific", "high_tier_annotation.csv")


# SUMMARY

summary = pd.Series(
    {
        "Total searches": len(df),
        "CSV files": len(files),
        "Institutions": df["Institution"].nunique(),
        "First search date": df["Date"].min(),
        "Last search date": df["Date"].max(),
        "Unparsed dates": df["Date"].isna().sum(),
        "Unparsed date percentage": df["Date"].isna().mean() * 100,
        "Distinct searchers": df["Name"].nunique(),
        "Distinct organizations": df["Org Name"].nunique(),
    }
)

summary.to_csv(
    OUTPUT_DIR / "dataset_summary.csv",
    header=["Value"],
)

print("\nDATASET SUMMARY")
print(summary.to_string())

print(f"\nAll results saved to: {OUTPUT_DIR.resolve()}")
