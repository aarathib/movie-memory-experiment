"""
Movie Memory Experiment: Participant-Level Summaries,
Cross-Variable Combinations & Demographic Interactions
=============================================================
Place this script in the same folder as all subject CSVs,
Demographic_data.xlsx, abruptmovies.csv, naturalmovies.csv,
and target_and_lures.csv.

Outputs → ./outputs/
"""

import os, glob, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from itertools import combinations

warnings.filterwarnings("ignore")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

PAL   = {"NB": "#2196F3", "AB": "#E91E63"}
PAL3  = {"BB": "#43A047", "EM": "#FB8C00"}
sns.set_theme(style="whitegrid", font_scale=1.1)

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔ {OUT}/{name}.png")

def cohens_d(a, b):
    a, b = np.array(a.dropna()), np.array(b.dropna())
    pooled = np.sqrt(((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2)
                     / (len(a)+len(b)-2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan

def ttest_report(label, a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        print(f"  {label}: insufficient data"); return None
    # t, p = stats.ttest_ind(a, b)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    d = cohens_d(a, b)
    print(f"  {label}: t({len(a)+len(b)-2})={t:.3f}, p={p:.4f}, d={d:.3f}  "
          f"[A={a.mean():.3f}±{a.std():.3f}  B={b.mean():.3f}±{b.std():.3f}]")
    return {"label": label, "t": t, "p": p, "d": d,
            "mean_A": a.mean(), "mean_B": b.mean(), "n_A": len(a), "n_B": len(b)}

def add_significance(ax, x1, x2, y, p):
    """Draw a bracket + significance star between two bar/box positions."""
    stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    h = y * 0.03
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.2, c="black")
    ax.text((x1+x2)/2, y+h, stars, ha="center", va="bottom", fontsize=10)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & PREPROCESS DATA (Contributed by Aarathi)
# ─────────────────────────────────────────────────────────────────────────────
tl = pd.read_csv("target_and_lures.csv")
tl["frame_type"] = tl["target_img"].str.extract(r"Vid\d+_(BB|EM)_T", expand=False)
tl["movie_id"]   = tl["movie_id"].astype(int)

ab_movies = pd.read_csv("abruptmovies.csv")[["path","duration"]].drop_duplicates()
nb_movies = pd.read_csv("naturalmovies.csv")[["path","duration"]].drop_duplicates()

# Extract movie_id from path for duration lookup
def extract_mid(path):
    m = re.search(r"(\d+)\.mp4", str(path))
    return int(m.group(1)) if m else np.nan

ab_movies["movie_id"] = ab_movies["path"].apply(extract_mid)
nb_movies["movie_id"] = nb_movies["path"].apply(extract_mid)
dur_map = {**dict(zip(ab_movies["movie_id"], ab_movies["duration"])),
           **dict(zip(nb_movies["movie_id"], nb_movies["duration"]))}

demo = pd.read_excel("Demographic_data.xlsx")
demo.columns       = demo.columns.str.strip()
demo["group"]      = demo["Sub ID"].str.extract(r"_(AB|NB)", flags=re.IGNORECASE)[0].str.upper()
demo["pid"]        = demo["Sub ID"].str.lower()
# Rename gender col robustly (may have trailing space)
gender_col = [c for c in demo.columns if c.lower().startswith("gender")][0]
demo["Gender"]     = demo[gender_col].str.strip()
demo["Handedness"] = demo["Handedness"].str.strip()
demo["Vision"]     = demo["Vision"].str.strip()
# Simplify Vision
demo["Vision_simple"] = demo["Vision"].replace(
    {"Corrected to normal": "Corrected", "Uncorrected vision difficulty": "Corrected"})

print(demo)

csv_files = glob.glob("sub*_recognitionstage_*.csv")
print(f"Found {len(csv_files)} subject files.")

all_recs, all_timing = [], []
skipped_files = []

for fpath in csv_files:
    fname = os.path.basename(fpath)
    m = re.match(r"(sub\d+_(AB|NB))_recognitionstage", fname, re.IGNORECASE)
    if not m:
        skipped_files.append((fname, "filename pattern mismatch"))
        continue
    pid, group = m.group(1).lower(), m.group(2).upper()

    try:
        df = pd.read_csv(fpath, low_memory=False)
    except Exception as e:
        print(f"  Error: {fname}: {e}")
        skipped_files.append((fname, f"read error: {e}"))
        continue

    # Timing
    # instr  = pd.to_numeric(df["instruction_2.stopped"], errors="coerce").dropna()
    # videos = pd.to_numeric(df["Videos.stopped"],        errors="coerce").dropna()
    # Timing — use .get() to handle files where column doesn't exist
    instr  = pd.to_numeric(df.get("instruction_2.stopped",  pd.Series(dtype=float)), errors="coerce").dropna()
    videos = pd.to_numeric(df.get("Videos.stopped",         pd.Series(dtype=float)), errors="coerce").dropna()
    enc_time = (videos.iloc[0] - instr.iloc[0]) / 60.0 if len(instr) and len(videos) else np.nan

    # Vigilance
    vig_col = next((c for c in ["vigilance_correct","movie.vigilance_resp.keys"] if c in df.columns), None)
    if vig_col == "vigilance_correct":
        n_vig = pd.to_numeric(df[vig_col], errors="coerce").sum()
    else:
        n_vig = np.nan

    all_timing.append({"pid": pid, "group": group,
                        "enc_time_min": enc_time, "n_vig_correct": n_vig})

    # rec = df[df["resp.corr"].notna()].copy()
    # Try resp.corr first, fall back to recogloop.resp.corr, skip file if neither exists
    corr_col = next((c for c in ["resp.corr", "recogloop.resp.corr"] if c in df.columns), None)
    if corr_col is None:
        print(f"  Skipping {fname}: no recognition response column found")
        skipped_files.append((fname, "no recognition response column"))
        continue
    rec = df[df[corr_col].notna()].copy()
    if rec.empty:
        skipped_files.append((fname, "no recognition trials (empty after filtering)"))
        continue

    rec["pid"], rec["group"] = pid, group

    def clean_num(series):
        return pd.to_numeric(series.astype(str).str.strip("[]'").str.split(",").str[0],
                             errors="coerce")

    for col in ["resp.corr","resp.rt","conf_radio.response",
                "recogloop.resp.corr","recogloop.resp.rt","recogloop.conf_radio.response"]:
        if col in rec.columns:
            rec[col] = clean_num(rec[col])

    # Response side
    if "resp.keys" in rec.columns:
        rec["resp_side"] = rec["resp.keys"].astype(str).str.extract(r"([lr])")

    all_recs.append(rec)

timing_df = pd.DataFrame(all_timing)
recog_df  = pd.concat(all_recs, ignore_index=True)

print(f"\nSkipped files ({len(skipped_files)}):")
for sfn, sreason in skipped_files:
    print(f"  {sfn} — {sreason}")

# ── Exclusions ────────────────────────────────────────────────────────────────
timing_df["sub_num"] = timing_df["pid"].str.extract(r"sub(\d+)")[0].astype(float)
excluded_pids = set(timing_df.loc[
    (timing_df["sub_num"] <= 13) | (timing_df["enc_time_min"] > 27.05), "pid"])
valid_pids = set(timing_df.loc[~timing_df["pid"].isin(excluded_pids), "pid"])
recog_df   = recog_df[recog_df["pid"].isin(valid_pids)].copy()
print(f"Valid participants: {len(valid_pids)}")

# ── Feature engineering ───────────────────────────────────────────────────────
recog_df["movie_id"]  = pd.to_numeric(recog_df["movie_id"], errors="coerce")
recog_df = recog_df.merge(tl[["movie_id","frame_type"]], on="movie_id", how="left")
recog_df["correct"]   = recog_df["resp.corr"].fillna(recog_df["recogloop.resp.corr"])
recog_df["rt"]        = recog_df["resp.rt"].fillna(recog_df["recogloop.resp.rt"])
recog_df["conf"]      = recog_df["conf_radio.response"].fillna(recog_df["recogloop.conf_radio.response"])
recog_df["rt_clean"]  = recog_df["rt"].where((recog_df["rt"] >= 0.2) & (recog_df["rt"] <= 15), np.nan)
recog_df["log_rt"]    = np.log(recog_df["rt_clean"])
recog_df["trial_pos"] = pd.to_numeric(recog_df["recogloop.thisTrialN"], errors="coerce")
recog_df["trial_block"] = pd.cut(recog_df["trial_pos"], bins=[-1,12,26,40],
                                  labels=["Early","Mid","Late"])
recog_df["video_duration"] = recog_df["movie_id"].map(dur_map)
recog_df["dur_split"]      = pd.qcut(recog_df["video_duration"], q=2,
                                      labels=["Short","Long"], duplicates="drop")
recog_df["conf_level"]     = pd.cut(recog_df["conf"], bins=[0,2,3,5],
                                     labels=["Low(1-2)","Med(3)","High(4-5)"])
recog_df["correct_label"]  = recog_df["correct"].map({1:"Correct", 0:"Incorrect"})

# ─────────────────────────────────────────────────────────────────────────────
# 2.  PARTICIPANT-LEVEL SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Building participant-level summary ───────────────────────────")

rows = []
for pid, g in recog_df.groupby("pid"):
    grp = g["group"].iloc[0]
    bb  = g[g["frame_type"]=="BB"]
    em  = g[g["frame_type"]=="EM"]

    # Accuracy
    acc_all = g["correct"].mean()
    acc_bb  = bb["correct"].mean() if len(bb) else np.nan
    acc_em  = em["correct"].mean() if len(em) else np.nan
    bb_em_diff = acc_bb - acc_em if not np.isnan(acc_bb) and not np.isnan(acc_em) else np.nan

    # REC = 2*P(correct) - 1  (bias-corrected, 2AFC)
    rec_all = 2*acc_all - 1
    rec_bb  = 2*acc_bb  - 1 if not np.isnan(acc_bb) else np.nan
    rec_em  = 2*acc_em  - 1 if not np.isnan(acc_em) else np.nan

    # RT
    mrt_all     = g["rt_clean"].median()
    mrt_correct = g.loc[g["correct"]==1,"rt_clean"].median()
    mrt_incorr  = g.loc[g["correct"]==0,"rt_clean"].median()
    mrt_bb      = bb["rt_clean"].median() if len(bb) else np.nan
    mrt_em      = em["rt_clean"].median() if len(em) else np.nan
    rt_spd_acc  = mrt_correct - mrt_incorr   # positive = correct slower

    # Confidence
    conf_all      = g["conf"].mean()
    conf_correct  = g.loc[g["correct"]==1,"conf"].mean()
    conf_incorrect= g.loc[g["correct"]==0,"conf"].mean()
    conf_bias     = conf_correct - conf_incorrect
    conf_rt_mean  = g["conf"].std()   # variability (decisiveness proxy)

    # Metacognitive calibration: correlation of conf with correctness
    if g[["conf","correct"]].dropna().shape[0] > 3:
        r_conf_corr, _ = stats.pearsonr(
            g["conf"].dropna(), g.loc[g["conf"].notna(),"correct"])
    else:
        r_conf_corr = np.nan

    # Response bias (% 'r' presses)
    if "resp_side" in g.columns:
        resp_bias = (g["resp_side"] == "r").mean()
    else:
        resp_bias = np.nan

    # Accuracy decline (correlation with trial position = fatigue)
    trial_acc = g[["trial_pos","correct"]].dropna()
    if len(trial_acc) > 3:
        r_fatigue, _ = stats.pearsonr(trial_acc["trial_pos"], trial_acc["correct"])
    else:
        r_fatigue = np.nan

    # Vigilance
    vig_row = timing_df[timing_df["pid"]==pid]
    n_vig = vig_row["n_vig_correct"].values[0] if len(vig_row) else np.nan
    enc_t = vig_row["enc_time_min"].values[0]  if len(vig_row) else np.nan

    rows.append({
        "pid": pid, "group": grp,
        # Accuracy
        "acc_all": acc_all, "acc_BB": acc_bb, "acc_EM": acc_em,
        "BB_EM_diff": bb_em_diff,
        # REC
        "REC_all": rec_all, "REC_BB": rec_bb, "REC_EM": rec_em,
        # RT
        "mrt_all": mrt_all, "mrt_correct": mrt_correct,
        "mrt_incorrect": mrt_incorr, "mrt_BB": mrt_bb, "mrt_EM": mrt_em,
        "rt_spd_acc_gap": rt_spd_acc,
        # Confidence
        "conf_mean": conf_all, "conf_correct": conf_correct,
        "conf_incorrect": conf_incorrect, "conf_bias": conf_bias,
        "conf_variability": conf_rt_mean,
        # Metacognition
        "r_conf_accuracy": r_conf_corr,
        # Other
        "response_bias_r": resp_bias,
        "fatigue_slope": r_fatigue,
        "n_vig_correct": n_vig,
        "enc_time_min": enc_t,
    })

subj_df = pd.DataFrame(rows)

# Merge demographics
subj_df = subj_df.merge(
    demo[["pid","Age","Gender","Handedness","Vision_simple"]],
    on="pid", how="left")

subj_df.to_csv(f"{OUT}/participant_level_summary.csv", index=False)
print(f"  ✔ Saved participant_level_summary.csv  (n={len(subj_df)})")
print("\nSummary preview:")
print(subj_df.groupby("group")[["acc_all","acc_BB","acc_EM","REC_all",
                                  "mrt_all","conf_mean"]].mean().round(3))

# ─────────────────────────────────────────────────────────────────────────────
# 3.  CROSS-VARIABLE COMBINATIONS  (experimental) 
# ─────────────────────────────────────────────────────────────────────────────

# contributed by Chandana Pappula

# ═══════════════════════════════════════════════════════════════════════════
# COMBO A: Group × Frame Type  (2×2 core interaction)
# ═══════════════════════════════════════════════════════════════════════════
print("\n── A: Group × Frame Type ────────────────────────────────────────")

ft_sub = subj_df[["pid","group","acc_BB","acc_EM","REC_BB","REC_EM",
                   "mrt_BB","mrt_EM","BB_EM_diff"]].copy()
ft_long = ft_sub.melt(id_vars=["pid","group"],
                       value_vars=["acc_BB","acc_EM"],
                       var_name="frame_type", value_name="accuracy")
ft_long["frame_type"] = ft_long["frame_type"].str.replace("acc_","")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("A: Group × Frame Type", fontsize=14, fontweight="bold")

# A1: Mean accuracy 2×2 bar
ax = axes[0]
means = ft_long.groupby(["group","frame_type"])["accuracy"].mean().reset_index()
sns.barplot(data=ft_long, x="frame_type", y="accuracy", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["BB","EM"], hue_order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1, label="Chance")
ax.set_ylim(0, 1.1); ax.set_xlabel("Frame Type"); ax.set_ylabel("Mean Accuracy")
ax.set_title("Accuracy: Group × Frame Type"); ax.legend(title="Group")

# A2: Within-person BB−EM difference by group
ax = axes[1]
sns.violinplot(data=subj_df, x="group", y="BB_EM_diff", palette=PAL,
               inner="box", cut=0, order=["NB","AB"], ax=ax)
sns.stripplot(data=subj_df, x="group", y="BB_EM_diff", palette=PAL,
              alpha=0.3, size=4, jitter=True, order=["NB","AB"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Group"); ax.set_ylabel("BB accuracy − EM accuracy")
ax.set_title("Within-person Boundary Advantage")

# A3: REC index BB vs EM by group
ax = axes[2]
rec_long = ft_sub.melt(id_vars=["pid","group"],
                        value_vars=["REC_BB","REC_EM"],
                        var_name="frame_type", value_name="REC")
rec_long["frame_type"] = rec_long["frame_type"].str.replace("REC_","")
sns.barplot(data=rec_long, x="frame_type", y="REC", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["BB","EM"], hue_order=["NB","AB"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Frame Type"); ax.set_ylabel("REC index")
ax.set_title("REC Index: Group × Frame Type"); ax.legend(title="Group")

plt.tight_layout()
save(fig, "A_group_x_frametype")

# Stats
print("  BB accuracy:  NB vs AB")
ttest_report("BB accuracy NB vs AB",
             subj_df[subj_df["group"]=="NB"]["acc_BB"],
             subj_df[subj_df["group"]=="AB"]["acc_BB"])
print("  EM accuracy:  NB vs AB")
ttest_report("EM accuracy NB vs AB",
             subj_df[subj_df["group"]=="NB"]["acc_EM"],
             subj_df[subj_df["group"]=="AB"]["acc_EM"])
print("  BB−EM diff:   NB vs AB (is boundary advantage stronger in NB?)")
ttest_report("BB-EM diff NB vs AB",
             subj_df[subj_df["group"]=="NB"]["BB_EM_diff"],
             subj_df[subj_df["group"]=="AB"]["BB_EM_diff"])

# ═══════════════════════════════════════════════════════════════════════════
# COMBO B: Group × Confidence Level
# ═══════════════════════════════════════════════════════════════════════════
print("\n── B: Group × Confidence ────────────────────────────────────────")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("B: Group × Confidence", fontsize=14, fontweight="bold")

# B1: Accuracy at each confidence level by group
ax = axes[0]
conf_acc = (recog_df.groupby(["group","conf_level"])["correct"]
            .mean().reset_index().dropna())
sns.barplot(data=conf_acc, x="conf_level", y="correct", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["Low(1-2)","Med(3)","High(4-5)"], hue_order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Confidence Level")
ax.set_ylabel("Mean Accuracy"); ax.set_title("Accuracy by Confidence × Group")
ax.legend(title="Group"); ax.tick_params(axis="x", labelrotation=10)

# B2: Confidence distribution: correct vs incorrect by group
ax = axes[1]
conf_dist = (recog_df.groupby(["group","correct_label","conf"])
             .size().reset_index(name="count"))
conf_dist["pct"] = conf_dist.groupby(["group","correct_label"])["count"].transform(
    lambda x: x/x.sum()*100)
sns.barplot(data=conf_dist[conf_dist["group"]=="NB"],
            x="conf", y="pct", hue="correct_label",
            palette={"Correct":"#4CAF50","Incorrect":"#F44336"}, ax=ax)
ax.set_title("NB: Confidence by Correctness")
ax.set_xlabel("Confidence (1–5)"); ax.set_ylabel("% of trials"); ax.legend(title="Response")

# B3: same for AB
ax = axes[2]
sns.barplot(data=conf_dist[conf_dist["group"]=="AB"],
            x="conf", y="pct", hue="correct_label",
            palette={"Correct":"#4CAF50","Incorrect":"#F44336"}, ax=ax)
ax.set_title("AB: Confidence by Correctness")
ax.set_xlabel("Confidence (1–5)"); ax.set_ylabel("% of trials"); ax.legend(title="Response")

plt.tight_layout()
save(fig, "B_group_x_confidence")

# B4: Metacognitive calibration: conf_correct vs conf_incorrect by group
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("B: Metacognitive Calibration", fontsize=14, fontweight="bold")

ax = axes[0]
cal_long = subj_df.melt(id_vars=["pid","group"],
                          value_vars=["conf_correct","conf_incorrect"],
                          var_name="trial_type", value_name="mean_conf")
cal_long["trial_type"] = cal_long["trial_type"].str.replace("conf_","").str.capitalize()
sns.boxplot(data=cal_long, x="trial_type", y="mean_conf", hue="group",
            palette=PAL, order=["Correct","Incorrect"], hue_order=["NB","AB"], ax=ax)
ax.set_xlabel("Trial Type"); ax.set_ylabel("Mean Confidence")
ax.set_title("Confidence on Correct vs Incorrect Trials"); ax.legend(title="Group")

ax = axes[1]
sns.violinplot(data=subj_df, x="group", y="conf_bias", palette=PAL,
               inner="box", cut=0, order=["NB","AB"], ax=ax)
sns.stripplot(data=subj_df, x="group", y="conf_bias", palette=PAL,
              alpha=0.35, size=4, jitter=True, order=["NB","AB"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Group"); ax.set_ylabel("Conf(correct) − Conf(incorrect)")
ax.set_title("Confidence Calibration Bias by Group")

plt.tight_layout()
save(fig, "B_metacognitive_calibration")

print("  Conf bias (NB vs AB):")
ttest_report("Confidence bias NB vs AB",
             subj_df[subj_df["group"]=="NB"]["conf_bias"],
             subj_df[subj_df["group"]=="AB"]["conf_bias"])
print("  Metacognitive r (NB vs AB):")
ttest_report("Metacognitive r NB vs AB",
             subj_df[subj_df["group"]=="NB"]["r_conf_accuracy"],
             subj_df[subj_df["group"]=="AB"]["r_conf_accuracy"])

# ═══════════════════════════════════════════════════════════════════════════
# COMBO C: Group × Trial Block  (fatigue / learning)
# ═══════════════════════════════════════════════════════════════════════════
print("\n── C: Group × Trial Block ───────────────────────────────────────")

block_acc = (recog_df.dropna(subset=["trial_block"])
             .groupby(["group","trial_block"])["correct"]
             .agg(["mean","sem"]).reset_index())
block_acc.columns = ["group","trial_block","accuracy","se"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("C: Group × Trial Block (Fatigue / Learning)", fontsize=14, fontweight="bold")

ax = axes[0]
for grp, col in PAL.items():
    sub = block_acc[block_acc["group"]==grp]
    ax.errorbar(sub["trial_block"].astype(str), sub["accuracy"],
                yerr=sub["se"]*1.96, marker="o", markersize=8,
                color=col, label=grp, linewidth=2, capsize=4)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0.3, 1.0); ax.set_xlabel("Trial Block")
ax.set_ylabel("Mean Accuracy"); ax.set_title("Accuracy Across Trial Blocks")
ax.legend(title="Group")

# Per-participant fatigue slope distribution
ax = axes[1]
sns.violinplot(data=subj_df, x="group", y="fatigue_slope", palette=PAL,
               inner="box", cut=0, order=["NB","AB"], ax=ax)
sns.stripplot(data=subj_df, x="group", y="fatigue_slope", palette=PAL,
              alpha=0.35, size=4, jitter=True, order=["NB","AB"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Group"); ax.set_ylabel("Correlation (trial position ~ accuracy)")
ax.set_title("Per-participant Fatigue Slope\n(negative = declining accuracy)")

plt.tight_layout()
save(fig, "C_group_x_trial_block")

print("  Fatigue slope (NB vs AB):")
ttest_report("Fatigue slope NB vs AB",
             subj_df[subj_df["group"]=="NB"]["fatigue_slope"],
             subj_df[subj_df["group"]=="AB"]["fatigue_slope"])

# ═══════════════════════════════════════════════════════════════════════════
# COMBO D: Group × Video Duration
# ═══════════════════════════════════════════════════════════════════════════
print("\n── D: Group × Video Duration ────────────────────────────────────")

dur_acc = (recog_df.dropna(subset=["dur_split"])
           .groupby(["group","dur_split"])["correct"]
           .agg(["mean","sem"]).reset_index())
dur_acc.columns = ["group","dur_split","accuracy","se"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("D: Group × Video Duration", fontsize=14, fontweight="bold")

ax = axes[0]
sns.barplot(data=recog_df.dropna(subset=["dur_split"]),
            x="dur_split", y="correct", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["Short","Long"], hue_order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Video Duration (median split)")
ax.set_ylabel("Mean Accuracy"); ax.set_title("Accuracy: Group × Duration Split")
ax.legend(title="Group")

# Scatter: video duration vs accuracy by group (item level)
ax = axes[1]
item_acc = (recog_df.groupby(["group","movie_id","video_duration"])["correct"]
            .mean().reset_index())
for grp, col in PAL.items():
    sub = item_acc[item_acc["group"]==grp]
    ax.scatter(sub["video_duration"], sub["correct"], color=col,
               alpha=0.6, s=50, label=grp)
    if len(sub) > 2:
        z = np.polyfit(sub["video_duration"].dropna(),
                       sub.loc[sub["video_duration"].notna(),"correct"], 1)
        xr = np.linspace(sub["video_duration"].min(), sub["video_duration"].max(), 50)
        ax.plot(xr, np.polyval(z, xr), color=col, linewidth=2)
ax.set_xlabel("Video Duration (s)"); ax.set_ylabel("Mean Accuracy (per video)")
ax.set_title("Duration–Accuracy Relationship (item-level)"); ax.legend(title="Group")

plt.tight_layout()
save(fig, "D_group_x_duration")

# ═══════════════════════════════════════════════════════════════════════════
# COMBO E: Group × Vigilance
# ═══════════════════════════════════════════════════════════════════════════
print("\n── E: Group × Vigilance ─────────────────────────────────────────")

subj_df["vigilance_flag"] = (subj_df["n_vig_correct"] >= 4).map(
    {True: "Attentive (≥4)", False: "Inattentive (<4)"})

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("E: Group × Vigilance", fontsize=14, fontweight="bold")

ax = axes[0]
vg = subj_df.dropna(subset=["vigilance_flag"])
sns.boxplot(data=vg, x="group", y="acc_all", hue="vigilance_flag",
            palette={"Attentive (≥4)":"#66BB6A","Inattentive (<4)":"#EF5350"},
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0.3, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("Overall Accuracy")
ax.set_title("Accuracy: Group × Vigilance"); ax.legend(title="Vigilance")

ax = axes[1]
sns.scatterplot(data=subj_df.dropna(subset=["n_vig_correct"]),
                x="n_vig_correct", y="acc_all", hue="group",
                palette=PAL, alpha=0.6, s=60, ax=ax)
for grp, col in PAL.items():
    sub = subj_df[subj_df["group"]==grp].dropna(subset=["n_vig_correct","acc_all"])
    if len(sub) > 2:
        z = np.polyfit(sub["n_vig_correct"], sub["acc_all"], 1)
        xr = np.linspace(sub["n_vig_correct"].min(), sub["n_vig_correct"].max(), 30)
        ax.plot(xr, np.polyval(z, xr), color=col, linewidth=2)
ax.set_xlabel("Vigilance trials correct (out of 5)")
ax.set_ylabel("Overall Accuracy"); ax.set_title("Vigilance–Accuracy Relationship")
ax.legend(title="Group")

plt.tight_layout()
save(fig, "E_group_x_vigilance")

for grp in ["NB","AB"]:
    sub = subj_df[subj_df["group"]==grp].dropna(subset=["n_vig_correct","acc_all"])
    if len(sub) > 2:
        r, p = stats.pearsonr(sub["n_vig_correct"], sub["acc_all"])
        print(f"  {grp}: r(vigilance, accuracy) = {r:.3f}, p = {p:.4f}")

# Contributed by Shreya
# ═══════════════════════════════════════════════════════════════════════════
# COMBO F: Frame Type × Confidence
# ═══════════════════════════════════════════════════════════════════════════
print("\n── F: Frame Type × Confidence ───────────────────────────────────")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("F: Frame Type × Confidence", fontsize=14, fontweight="bold")

# F1: Mean confidence per frame type per group
ax = axes[0]
ft_conf = (recog_df[recog_df["frame_type"].isin(["BB","EM"])]
           .groupby(["group","frame_type"])["conf"]
           .mean().reset_index())
sns.barplot(data=recog_df[recog_df["frame_type"].isin(["BB","EM"])],
            x="frame_type", y="conf", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["BB","EM"], hue_order=["NB","AB"], ax=ax)
ax.set_xlabel("Frame Type"); ax.set_ylabel("Mean Confidence (1–5)")
ax.set_title("Confidence: Frame Type × Group"); ax.legend(title="Group")

# F2: Accuracy at each confidence level, split by frame type
ax = axes[1]
ft_conf_acc = (recog_df[recog_df["frame_type"].isin(["BB","EM"])]
               .dropna(subset=["conf_level"])
               .groupby(["frame_type","conf_level"])["correct"]
               .mean().reset_index())
sns.lineplot(data=ft_conf_acc, x="conf_level", y="correct",
             hue="frame_type", palette=PAL3, marker="o",
             markersize=9, linewidth=2.5, ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Confidence Level")
ax.set_ylabel("Mean Accuracy"); ax.set_title("Accuracy by Confidence × Frame Type")
ax.legend(title="Frame Type")

plt.tight_layout()
save(fig, "F_frametype_x_confidence")

# ═══════════════════════════════════════════════════════════════════════════
# COMBO G: Correct × Confidence × Group  (full breakdown)
# ═══════════════════════════════════════════════════════════════════════════
print("\n── G: Correct × Confidence × Group ─────────────────────────────")

heatmap_data = (recog_df.dropna(subset=["conf","correct_label"])
                .groupby(["group","correct_label","conf"])
                .size().reset_index(name="n"))
heatmap_data["pct"] = heatmap_data.groupby(["group","correct_label"])["n"].transform(
    lambda x: x/x.sum()*100)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("G: Correct × Confidence × Group", fontsize=14, fontweight="bold")

for i, grp in enumerate(["NB","AB"]):
    ax = axes[i]
    piv = (heatmap_data[heatmap_data["group"]==grp]
           .pivot(index="correct_label", columns="conf", values="pct")
           .fillna(0))
    if piv.empty or piv.shape[1] == 0:
        ax.text(0.5, 0.5, f"No data for {grp}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{grp} Group: insufficient data")
        continue
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=ax, linewidths=0.5, cbar_kws={"label": "% of trials"})
    ax.set_title(f"{grp} Group: Confidence × Correctness")
    ax.set_xlabel("Confidence Rating"); ax.set_ylabel("")

plt.tight_layout()
save(fig, "G_correct_x_confidence_x_group")

# ═══════════════════════════════════════════════════════════════════════════
# COMBO H: Speed-Accuracy Tradeoff
# ═══════════════════════════════════════════════════════════════════════════
print("\n── H: Speed-Accuracy Tradeoff ───────────────────────────────────")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("H: Speed–Accuracy Tradeoff", fontsize=14, fontweight="bold")

ax = axes[0]
sns.scatterplot(data=subj_df, x="mrt_all", y="acc_all", hue="group",
                palette=PAL, alpha=0.65, s=60, ax=ax)
for grp, col in PAL.items():
    sub = subj_df[subj_df["group"]==grp].dropna(subset=["mrt_all","acc_all"])
    if len(sub) > 2:
        z = np.polyfit(sub["mrt_all"], sub["acc_all"], 1)
        xr = np.linspace(sub["mrt_all"].min(), sub["mrt_all"].max(), 50)
        ax.plot(xr, np.polyval(z, xr), color=col, linewidth=2)
ax.set_xlabel("Median RT (s)"); ax.set_ylabel("Overall Accuracy")
ax.set_title("Speed–Accuracy: Per Participant"); ax.legend(title="Group")

ax = axes[1]
rt_corr = (recog_df.groupby(["group","correct_label"])["rt_clean"]
           .median().reset_index())
sns.barplot(data=rt_corr, x="correct_label", y="rt_clean", hue="group",
            palette=PAL, capsize=0.07, errwidth=1.8,
            order=["Correct","Incorrect"], hue_order=["NB","AB"], ax=ax)
ax.set_xlabel("Trial Outcome"); ax.set_ylabel("Median RT (s)")
ax.set_title("RT on Correct vs Incorrect Trials"); ax.legend(title="Group")

plt.tight_layout()
save(fig, "H_speed_accuracy_tradeoff")

for grp in ["NB","AB"]:
    sub = subj_df[subj_df["group"]==grp].dropna(subset=["mrt_all","acc_all"])
    if len(sub) > 2:
        r, p = stats.pearsonr(sub["mrt_all"], sub["acc_all"])
        print(f"  {grp}: r(RT, accuracy) = {r:.3f}, p = {p:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  DEMOGRAPHICS × EXPERIMENTAL VARIABLES
#     (Gender, Handedness, Vision only)
# ─────────────────────────────────────────────────────────────────────────────

DEMO_VARS = {
    "Gender":      {"order": ["Male","Female"],     "pal": {"Male":"#5C6BC0","Female":"#EC407A"}},
    "Handedness":  {"order": ["Right handed","Left Handed"], "pal": {"Right handed":"#26A69A","Left Handed":"#FF7043"}},
    "Vision_simple":{"order": ["Normal","Corrected"],"pal": {"Normal":"#AB47BC","Corrected":"#FFA726"}},
}

# ── Balance check: are demographics evenly distributed across NB/AB? ─────────
print("\n── Demographics balance check across NB/AB ──────────────────────")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Demographic Balance: NB vs AB Groups", fontsize=13, fontweight="bold")

for i, (dvar, cfg) in enumerate(DEMO_VARS.items()):
    ax = axes[i]
    counts = (subj_df.dropna(subset=[dvar])
              .groupby(["group", dvar]).size().unstack(fill_value=0))
    print(f"{dvar} distribution:")
    print(counts)
    counts.T.plot(kind="bar", ax=ax, color=[PAL["NB"], PAL["AB"]], rot=25, edgecolor="white")
    ax.set_title(f"{dvar} by Group"); ax.set_xlabel("")
    ax.set_ylabel("Count"); ax.legend(title="Group")
    # Chi-square test
    if counts.shape[1] >= 2:
        chi2, p, *_ = stats.chi2_contingency(counts)
        ax.set_title(f"{dvar} by Group\nχ²={chi2:.2f}, p={p:.3f}")

plt.tight_layout()
save(fig, "DEMO_balance_check")

# ═══════════════════════════════════════════════════════════════════════════
# DEMO COMBO 1: Gender × Group × Accuracy
# ═══════════════════════════════════════════════════════════════════════════
print("\n── DEMO 1: Gender × Group × Accuracy ───────────────────────────")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("DEMO 1: Gender × Group × Accuracy", fontsize=14, fontweight="bold")

ax = axes[0]
gen_grp = subj_df.dropna(subset=["Gender"])
sns.barplot(data=gen_grp[gen_grp["Gender"].isin(["Male","Female"])],
            x="group", y="acc_all", hue="Gender",
            palette=DEMO_VARS["Gender"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("Overall Accuracy")
ax.set_title("Overall Accuracy: Gender × Group"); ax.legend(title="Gender")

ax = axes[1]
sns.barplot(data=gen_grp[gen_grp["Gender"].isin(["Male","Female"])],
            x="group", y="acc_BB", hue="Gender",
            palette=DEMO_VARS["Gender"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("BB Accuracy")
ax.set_title("BB Accuracy: Gender × Group"); ax.legend(title="Gender")

ax = axes[2]
sns.barplot(data=gen_grp[gen_grp["Gender"].isin(["Male","Female"])],
            x="group", y="conf_mean", hue="Gender",
            palette=DEMO_VARS["Gender"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.set_xlabel("Group"); ax.set_ylabel("Mean Confidence")
ax.set_title("Confidence: Gender × Group"); ax.legend(title="Gender")

plt.tight_layout()
save(fig, "DEMO1_gender_x_group_accuracy")

# Stats: within each gender, does NB still outperform AB?
for gender in ["Male","Female"]:
    sub = subj_df[subj_df["Gender"]==gender]
    r = ttest_report(f"NB vs AB | {gender} | acc_all",
                     sub[sub["group"]=="NB"]["acc_all"],
                     sub[sub["group"]=="AB"]["acc_all"])

# ═══════════════════════════════════════════════════════════════════════════
# DEMO COMBO 2: Gender × Frame Type
# ═══════════════════════════════════════════════════════════════════════════
print("\n── DEMO 2: Gender × Frame Type ──────────────────────────────────")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("DEMO 2: Gender × Frame Type", fontsize=14, fontweight="bold")

ft_gen = subj_df.dropna(subset=["Gender"]).melt(
    id_vars=["pid","group","Gender"],
    value_vars=["acc_BB","acc_EM"], var_name="frame_type", value_name="accuracy")
ft_gen["frame_type"] = ft_gen["frame_type"].str.replace("acc_","")

ax = axes[0]
sns.barplot(data=ft_gen[ft_gen["Gender"].isin(["Male","Female"])],
            x="frame_type", y="accuracy", hue="Gender",
            palette=DEMO_VARS["Gender"]["pal"], capsize=0.07,
            order=["BB","EM"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Frame Type"); ax.set_ylabel("Mean Accuracy")
ax.set_title("Accuracy by Frame Type × Gender"); ax.legend(title="Gender")

ax = axes[1]
bb_em_gen = subj_df[subj_df["Gender"].isin(["Male","Female"])].dropna(subset=["BB_EM_diff"])
sns.violinplot(data=bb_em_gen, x="Gender", y="BB_EM_diff",
               palette=DEMO_VARS["Gender"]["pal"], inner="box", cut=0,
               order=["Male","Female"], ax=ax)
sns.stripplot(data=bb_em_gen, x="Gender", y="BB_EM_diff",
              palette=DEMO_VARS["Gender"]["pal"],
              alpha=0.35, size=4, jitter=True, order=["Male","Female"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Gender"); ax.set_ylabel("BB − EM accuracy")
ax.set_title("Boundary Advantage by Gender")

plt.tight_layout()
save(fig, "DEMO2_gender_x_frametype")

# ═══════════════════════════════════════════════════════════════════════════
# DEMO COMBO 3: Handedness × Group × Accuracy + Response Bias
# ═══════════════════════════════════════════════════════════════════════════
print("\n── DEMO 3: Handedness × Group ───────────────────────────────────")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("DEMO 3: Handedness × Group", fontsize=14, fontweight="bold")

hand_sub = subj_df.dropna(subset=["Handedness"])

ax = axes[0]
sns.barplot(data=hand_sub,
            x="group", y="acc_all", hue="Handedness",
            palette=DEMO_VARS["Handedness"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("Overall Accuracy")
ax.set_title("Accuracy: Handedness × Group"); ax.legend(title="Handedness", fontsize=8)

ax = axes[1]
sns.barplot(data=hand_sub,
            x="group", y="mrt_all", hue="Handedness",
            palette=DEMO_VARS["Handedness"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.set_xlabel("Group"); ax.set_ylabel("Median RT (s)")
ax.set_title("RT: Handedness × Group\n(Left-handers may be slower on right-hand keys)")
ax.legend(title="Handedness", fontsize=8)

ax = axes[2]
if "response_bias_r" in subj_df.columns:
    sns.barplot(data=hand_sub,
                x="group", y="response_bias_r", hue="Handedness",
                palette=DEMO_VARS["Handedness"]["pal"], capsize=0.07,
                order=["NB","AB"], ax=ax)
    ax.axhline(0.5, color="gray", linestyle="--", lw=1, label="No bias")
    ax.set_xlabel("Group"); ax.set_ylabel("P(press 'r' key)")
    ax.set_title("Response Side Bias by Handedness")
    ax.legend(title="Handedness", fontsize=8)

plt.tight_layout()
save(fig, "DEMO3_handedness_x_group")

print("  RT: Right vs Left handed (RT confound check)")
ttest_report("RT Right vs Left handed",
             hand_sub[hand_sub["Handedness"]=="Right handed"]["mrt_all"],
             hand_sub[hand_sub["Handedness"]=="Left Handed"]["mrt_all"])

# ═══════════════════════════════════════════════════════════════════════════
# DEMO COMBO 4: Vision × Group × Accuracy (and difficulty proxy)
# ═══════════════════════════════════════════════════════════════════════════
print("\n── DEMO 4: Vision × Group × Accuracy ───────────────────────────")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("DEMO 4: Vision × Group × Accuracy", fontsize=14, fontweight="bold")

vis_sub = subj_df.dropna(subset=["Vision_simple"])

ax = axes[0]
sns.barplot(data=vis_sub, x="group", y="acc_all", hue="Vision_simple",
            palette=DEMO_VARS["Vision_simple"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("Overall Accuracy")
ax.set_title("Accuracy: Vision × Group"); ax.legend(title="Vision")

ax = axes[1]
sns.barplot(data=vis_sub, x="group", y="acc_BB", hue="Vision_simple",
            palette=DEMO_VARS["Vision_simple"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Group"); ax.set_ylabel("BB Accuracy")
ax.set_title("BB Accuracy: Vision × Group\n(corrected vision vs frame discrimination)")
ax.legend(title="Vision")

ax = axes[2]
sns.barplot(data=vis_sub, x="group", y="conf_mean", hue="Vision_simple",
            palette=DEMO_VARS["Vision_simple"]["pal"], capsize=0.07,
            order=["NB","AB"], ax=ax)
ax.set_xlabel("Group"); ax.set_ylabel("Mean Confidence")
ax.set_title("Confidence: Vision × Group")
ax.legend(title="Vision")

plt.tight_layout()
save(fig, "DEMO4_vision_x_group_accuracy")

print("  Accuracy: Normal vs Corrected vision (confound check)")
ttest_report("Accuracy Normal vs Corrected vision",
             vis_sub[vis_sub["Vision_simple"]=="Normal"]["acc_all"],
             vis_sub[vis_sub["Vision_simple"]=="Corrected"]["acc_all"])

# ═══════════════════════════════════════════════════════════════════════════
# DEMO COMBO 5: Vision × Frame Type  (key interaction)
# ═══════════════════════════════════════════════════════════════════════════
print("\n── DEMO 5: Vision × Frame Type ──────────────────────────────────")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("DEMO 5: Vision × Frame Type\n(Does corrected vision affect BB vs EM differently?)",
             fontsize=13, fontweight="bold")

vis_ft = vis_sub.melt(id_vars=["pid","group","Vision_simple"],
                       value_vars=["acc_BB","acc_EM"],
                       var_name="frame_type", value_name="accuracy")
vis_ft["frame_type"] = vis_ft["frame_type"].str.replace("acc_","")

ax = axes[0]
sns.barplot(data=vis_ft, x="frame_type", y="accuracy", hue="Vision_simple",
            palette=DEMO_VARS["Vision_simple"]["pal"], capsize=0.07,
            order=["BB","EM"], ax=ax)
ax.axhline(0.5, color="gray", linestyle="--", lw=1)
ax.set_ylim(0, 1.1); ax.set_xlabel("Frame Type"); ax.set_ylabel("Mean Accuracy")
ax.set_title("Accuracy: Vision × Frame Type"); ax.legend(title="Vision")

ax = axes[1]
sns.violinplot(data=vis_sub, x="Vision_simple", y="BB_EM_diff",
               palette=DEMO_VARS["Vision_simple"]["pal"],
               inner="box", cut=0, order=["Normal","Corrected"], ax=ax)
sns.stripplot(data=vis_sub, x="Vision_simple", y="BB_EM_diff",
              palette=DEMO_VARS["Vision_simple"]["pal"],
              alpha=0.35, size=4, jitter=True, order=["Normal","Corrected"], ax=ax)
ax.axhline(0, color="gray", linestyle="--", lw=1)
ax.set_xlabel("Vision"); ax.set_ylabel("BB − EM accuracy")
ax.set_title("Boundary Advantage by Vision")

plt.tight_layout()
save(fig, "DEMO5_vision_x_frametype")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  SUMMARY CORRELATION MATRIX  (participant-level)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Correlation matrix ───────────────────────────────────────────")

corr_vars = ["acc_all","acc_BB","acc_EM","BB_EM_diff","REC_all",
             "mrt_all","conf_mean","conf_bias","r_conf_accuracy",
             "fatigue_slope","n_vig_correct","enc_time_min","Age"]
corr_df = subj_df[corr_vars].dropna(how="all")
corr_mat = corr_df.corr()

fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.4, ax=ax,
            cbar_kws={"label": "Pearson r"},
            annot_kws={"size": 8})
ax.set_title("Participant-Level Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
save(fig, "CORR_participant_level_matrix")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  MULTIPLE COMPARISON SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Multiple comparisons note ────────────────────────────────────")
print("""
  Tests run above are exploratory. Apply FDR correction (Benjamini-Hochberg)
  when reporting the full set. Confirmatory tests (Group × Frame Type) should
  be reported with Bonferroni correction. Demographic interaction tests are
  hypothesis-generating only.
""")

print(f"\n✅  All figures saved to ./{OUT}/")
