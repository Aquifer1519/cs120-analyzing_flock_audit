import pandas as pd, glob, re
from pathlib import Path

frames = []
for f in glob.glob("data/*.csv"):
    d = pd.read_csv(f, low_memory=False)
    d.columns = d.columns.str.strip()
    d["host"] = Path(f).parts[0]
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["t"] = pd.to_datetime(df["Search Time"], utc=True, errors="coerce", format="ISO8601")
df["r"] = df["Reason"].fillna("").astype(str).str.lower().str.strip()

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


def tier(s):
    if s == "":
        return "blank"
    if re.fullmatch(r"[\d\s\-/]+", s) or (len(s) >= 5 and re.search(r"\d{2,}", s)):
        return "id_like"
    if len(s) < 3 or s in JUNK or (len(s) >= 5 and not re.search(r"[aeiou]", s)):
        return "junk"
    return "generic" if s in GENERIC else "specific"


df["tier"] = df["r"].map(tier)

df["period"] = (df.t >= pd.Timestamp("2025-06-01", tz="UTC")).map(
    {False: "before_jun2025", True: "from_jun2025"}
)
print(pd.crosstab(df.period, df.tier, normalize="index").round(3))
print(df["Case #"].notna().groupby(df.period).mean().round(3))
print(sorted({str(Path(f).parent) for f in glob.glob("**/*.csv", recursive=True)}))
print("distinct searchers:", df["Name"].nunique())  # count only, never print names


print("rows", len(df), "hosts", df.host.nunique(), "range", df.t.min(), df.t.max())
print(
    "share empty:\n",
    df[["License Plate", "Case #", "Filters", "Text Prompt", "Moderation"]]
    .isna()
    .mean()
    .round(3),
)
print("reason tiers:\n", df.tier.value_counts(normalize=True).round(3))
print(
    "top-10 reasons share:",
    df.loc[df.r != "", "r"].value_counts(normalize=True).head(10).sum().round(3),
)
print(
    "networks searched pctiles:\n",
    df["Total Networks Searched"].quantile([0.5, 0.9, 0.99]),
    df["Total Networks Searched"].max(),
)
print("search types:\n", df["Search Type"].value_counts())
print("distinct searching orgs:", df["Org Name"].nunique())
print(
    df.groupby(df.t.dt.to_period("M"))
    .tier.value_counts(normalize=True)
    .unstack()
    .round(3)
)
print(df["Search Time"].head(5).tolist())
df["t"] = pd.to_datetime(df["Search Time"], utc=True, errors="coerce", format="mixed")
print("unparsed:", df.t.isna().mean().round(3), "range", df.t.min(), df.t.max())
df["month"] = df.t.dt.strftime("%Y-%m")
print(df.host.value_counts())
print("rows per month:\n", df.month.value_counts().sort_index())
print(pd.crosstab(df.month, df.tier, normalize="index").round(3))
print(
    "case # filled by month:\n", df["Case #"].notna().groupby(df.month).mean().round(3)
)
print(
    "top-10 orgs share:",
    df["Org Name"].value_counts(normalize=True).head(10).sum().round(3),
)
print(pd.crosstab(df["Search Type"], df.tier, normalize="index").round(3))
print(df.groupby("Search Type")["Total Networks Searched"].median())
print(df[df.tier == "junk"]["r"].value_counts().head(25))
df[df.tier == "junk"]["r"].sample(100, random_state=0).to_csv(
    "junk_sample.csv", index=False
)
df[df.tier == "specific"]["r"].sample(100, random_state=0).to_csv(
    "specific_sample.csv", index=False
)
