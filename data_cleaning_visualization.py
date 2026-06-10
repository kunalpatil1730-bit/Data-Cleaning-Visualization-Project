"""
========================================================
  Data Cleaning & Visualization Project
  Dataset: E-Commerce Sales (synthetic, intentionally messy)
  Covers : Missing values · Duplicates · Outliers ·
           Type coercion · Feature engineering ·
           Multi-panel dashboard
========================================================
"""

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot  as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches  as mpatches
import seaborn as sns
from   io import StringIO
import warnings
warnings.filterwarnings("ignore")

# ── colour palette ───────────────────────────────────────
PALETTE = {
    "bg"      : "#0F1117",
    "panel"   : "#1A1D27",
    "accent1" : "#6C63FF",
    "accent2" : "#FF6584",
    "accent3" : "#43D9A2",
    "accent4" : "#FFB347",
    "text"    : "#E8EAF0",
    "subtext" : "#9095A8",
    "grid"    : "#2A2D3A",
}
CAT_COLORS = [PALETTE["accent1"], PALETTE["accent2"],
              PALETTE["accent3"], PALETTE["accent4"],
              "#A78BFA", "#34D399", "#F87171", "#60A5FA"]

# ════════════════════════════════════════════════════════
#  1.  GENERATE RAW (MESSY) DATASET
# ════════════════════════════════════════════════════════
np.random.seed(42)
N = 1200

categories  = ["Electronics", "Clothing", "Home & Kitchen",
               "Sports", "Books", "Beauty"]
regions     = ["North", "South", "East", "West", "Central"]
pay_methods = ["Credit Card", "Debit Card", "UPI",
               "Net Banking", "Wallet"]

raw = pd.DataFrame({
    "order_id"     : [f"ORD{str(i).zfill(5)}" for i in range(1, N+1)],
    "order_date"   : pd.date_range("2023-01-01", periods=N, freq="7h"),
    "customer_id"  : np.random.randint(1000, 5000, N),
    "category"     : np.random.choice(categories, N,
                       p=[0.30, 0.22, 0.18, 0.12, 0.10, 0.08]),
    "product_price": np.round(np.random.lognormal(5.5, 1.1, N), 2),
    "quantity"     : np.random.randint(1, 8, N),
    "discount_pct" : np.round(np.random.choice(
                       [0, 5, 10, 15, 20, 25, 30], N,
                       p=[0.30, 0.18, 0.20, 0.12, 0.10, 0.06, 0.04]), 0),
    "region"       : np.random.choice(regions, N),
    "payment_method": np.random.choice(pay_methods, N),
    "rating"       : np.round(np.random.normal(3.8, 0.9, N).clip(1, 5), 1),
    "return_flag"  : np.random.choice([0, 1], N, p=[0.85, 0.15]),
})

# ── inject messiness ─────────────────────────────────────
# a) Missing values
miss_idx = np.random.choice(N, 160, replace=False)
raw.loc[miss_idx[:60],  "product_price"] = np.nan
raw.loc[miss_idx[60:110], "rating"]      = np.nan
raw.loc[miss_idx[110:],   "region"]      = np.nan

# b) Duplicates
dup = raw.sample(45, random_state=7)
raw = pd.concat([raw, dup], ignore_index=True)

# c) Outliers (price spikes)
raw.loc[np.random.choice(raw.index, 25, replace=False), "product_price"] = \
    np.random.uniform(15000, 50000, 25)

# d) Inconsistent strings
raw.loc[raw.sample(30).index, "category"] = \
    raw.loc[raw.sample(30).index, "category"].str.lower()
raw.loc[raw.sample(15).index, "region"] = \
    raw.loc[raw.sample(15).index, "region"].str.upper()

# e) Wrong dtypes
raw["quantity"]    = raw["quantity"].astype(str)   # should be int
raw["return_flag"] = raw["return_flag"].astype(str) # should be int

RAW_SHAPE = raw.shape
print(f"Raw dataset  : {RAW_SHAPE[0]} rows × {RAW_SHAPE[1]} cols")

# ════════════════════════════════════════════════════════
#  2.  DATA CLEANING PIPELINE
# ════════════════════════════════════════════════════════
log = []   # cleaning audit log

df = raw.copy()

## 2-A  Drop exact duplicates
before = len(df)
df.drop_duplicates(inplace=True)
removed = before - len(df)
log.append(f"Duplicates removed          : {removed}")

## 2-B  Standardise strings (title-case)
df["category"] = df["category"].str.strip().str.title()
df["region"]   = df["region"].str.strip().str.title()
log.append("String casing standardised  : category, region")

## 2-C  Fix dtypes
df["quantity"]    = pd.to_numeric(df["quantity"],    errors="coerce").fillna(1).astype(int)
df["return_flag"] = pd.to_numeric(df["return_flag"], errors="coerce").fillna(0).astype(int)
log.append("Dtypes fixed                : quantity → int, return_flag → int")

## 2-D  Handle missing values
# product_price → median per category
price_median = df.groupby("category")["product_price"].transform("median")
null_price   = df["product_price"].isna().sum()
df["product_price"].fillna(price_median, inplace=True)
log.append(f"Missing product_price filled: {null_price} rows (category median)")

# rating → overall median
null_rating = df["rating"].isna().sum()
df["rating"].fillna(df["rating"].median(), inplace=True)
log.append(f"Missing rating filled       : {null_rating} rows (overall median)")

# region → mode
null_region = df["region"].isna().sum()
df["region"].fillna(df["region"].mode()[0], inplace=True)
log.append(f"Missing region filled       : {null_region} rows (mode)")

## 2-E  Outlier removal — IQR on product_price
Q1, Q3 = df["product_price"].quantile([0.25, 0.75])
IQR    = Q3 - Q1
upper  = Q3 + 3 * IQR
before = len(df)
df = df[df["product_price"] <= upper]
log.append(f"Outliers removed (price)    : {before - len(df)} rows (IQR × 3 fence)")

## 2-F  Feature engineering
df["revenue"]      = (df["product_price"] * df["quantity"]
                      * (1 - df["discount_pct"] / 100)).round(2)
df["order_month"]  = df["order_date"].dt.month
df["order_quarter"]= df["order_date"].dt.to_period("Q").astype(str)
df["high_value"]   = (df["revenue"] > df["revenue"].quantile(0.75)).astype(int)
log.append("Features engineered         : revenue, order_month, order_quarter, high_value")

CLEAN_SHAPE = df.shape
log.append(f"\nFinal dataset               : {CLEAN_SHAPE[0]} rows × {CLEAN_SHAPE[1]} cols")

print("\n── Cleaning Log ────────────────────────────")
for l in log: print(" ", l)

# ════════════════════════════════════════════════════════
#  3.  AGGREGATE STATISTICS FOR CHARTS
# ════════════════════════════════════════════════════════
rev_by_cat  = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
rev_by_reg  = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
monthly_rev = df.groupby("order_month")["revenue"].sum()
pay_counts  = df["payment_method"].value_counts()
return_rate = df.groupby("category")["return_flag"].mean().sort_values() * 100
rating_dist = df["rating"].value_counts().sort_index()
top_products= (df.groupby("category")
                 .agg(avg_price=("product_price","mean"),
                      avg_rating=("rating","mean"),
                      order_count=("order_id","count"))
                 .reset_index())

month_names = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

# ════════════════════════════════════════════════════════
#  4.  DASHBOARD  (3 × 3 grid)
# ════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.facecolor"  : PALETTE["bg"],
    "axes.facecolor"    : PALETTE["panel"],
    "axes.edgecolor"    : PALETTE["grid"],
    "axes.labelcolor"   : PALETTE["text"],
    "axes.titlecolor"   : PALETTE["text"],
    "xtick.color"       : PALETTE["subtext"],
    "ytick.color"       : PALETTE["subtext"],
    "grid.color"        : PALETTE["grid"],
    "grid.linewidth"    : 0.6,
    "text.color"        : PALETTE["text"],
    "font.family"       : "DejaVu Sans",
    "font.size"         : 9,
})

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor(PALETTE["bg"])

# title strip
fig.text(0.50, 0.975, "E-Commerce Sales  ·  Data Cleaning & Analytics Dashboard",
         ha="center", va="top", fontsize=16, fontweight="bold",
         color=PALETTE["text"])
fig.text(0.50, 0.958,
         f"Raw: {RAW_SHAPE[0]} rows  →  Cleaned: {CLEAN_SHAPE[0]} rows  ·  "
         f"{CLEAN_SHAPE[1]} features  ·  Period: Jan–Dec 2023",
         ha="center", va="top", fontsize=9, color=PALETTE["subtext"])

gs = gridspec.GridSpec(3, 3, figure=fig,
                       left=0.055, right=0.97,
                       top=0.935, bottom=0.07,
                       hspace=0.52, wspace=0.38)

# ── helper ───────────────────────────────────────────────
def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=10, fontweight="bold",
                 color=PALETTE["text"], pad=8)
    ax.set_xlabel(xlabel, fontsize=8, color=PALETTE["subtext"])
    ax.set_ylabel(ylabel, fontsize=8, color=PALETTE["subtext"])
    ax.grid(axis="y", alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color(PALETTE["grid"])

# ── Panel 1 : Revenue by Category (horizontal bar) ──────
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.barh(rev_by_cat.index, rev_by_cat.values / 1e6,
                color=CAT_COLORS[:len(rev_by_cat)], height=0.6, edgecolor="none")
for bar, val in zip(bars, rev_by_cat.values / 1e6):
    ax1.text(val + 0.02, bar.get_y() + bar.get_height()/2,
             f"₹{val:.1f}M", va="center", fontsize=7.5, color=PALETTE["text"])
style_ax(ax1, "Revenue by Category", "Revenue (₹ Million)")
ax1.set_xlim(0, rev_by_cat.max() / 1e6 * 1.22)
ax1.grid(axis="x", alpha=0.4); ax1.grid(axis="y", alpha=0)

# ── Panel 2 : Monthly Revenue Trend (line) ──────────────
ax2 = fig.add_subplot(gs[0, 1])
x = monthly_rev.index
y = monthly_rev.values / 1e6
ax2.plot(x, y, color=PALETTE["accent1"], linewidth=2.5, marker="o",
         markersize=5, markerfacecolor=PALETTE["bg"], markeredgewidth=2)
ax2.fill_between(x, y, alpha=0.12, color=PALETTE["accent1"])
ax2.set_xticks(x)
ax2.set_xticklabels([month_names[m-1] for m in x], fontsize=7.5, rotation=45)
style_ax(ax2, "Monthly Revenue Trend", "Month", "Revenue (₹ Million)")

# ── Panel 3 : Payment Method Share (donut) ──────────────
ax3 = fig.add_subplot(gs[0, 2])
wedges, texts, autos = ax3.pie(
    pay_counts.values,
    labels=None,
    autopct="%1.1f%%",
    colors=CAT_COLORS[:len(pay_counts)],
    startangle=90,
    pctdistance=0.75,
    wedgeprops=dict(width=0.5, edgecolor=PALETTE["bg"], linewidth=2),
)
for at in autos:
    at.set_fontsize(7.5); at.set_color(PALETTE["text"])
ax3.legend(pay_counts.index, loc="lower center",
           bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7,
           frameon=False, labelcolor=PALETTE["text"])
ax3.set_title("Payment Method Distribution", fontsize=10,
              fontweight="bold", color=PALETTE["text"], pad=8)

# ── Panel 4 : Revenue by Region (bar) ───────────────────
ax4 = fig.add_subplot(gs[1, 0])
cols4 = [PALETTE["accent3"] if r == rev_by_reg.idxmax() else PALETTE["accent1"]
         for r in rev_by_reg.index]
b4 = ax4.bar(rev_by_reg.index, rev_by_reg.values / 1e6,
             color=cols4, edgecolor="none", width=0.55)
for bar, val in zip(b4, rev_by_reg.values / 1e6):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.015,
             f"₹{val:.1f}M", ha="center", fontsize=7.5, color=PALETTE["text"])
style_ax(ax4, "Revenue by Region", "Region", "Revenue (₹ Million)")

# ── Panel 5 : Return Rate by Category (lollipop) ────────
ax5 = fig.add_subplot(gs[1, 1])
for i, (cat, rate) in enumerate(return_rate.items()):
    color = PALETTE["accent2"] if rate > return_rate.mean() else PALETTE["accent3"]
    ax5.hlines(cat, 0, rate, color=PALETTE["grid"], linewidth=1.5)
    ax5.plot(rate, cat, "o", color=color, markersize=10, zorder=5)
    ax5.text(rate + 0.2, cat, f"{rate:.1f}%", va="center",
             fontsize=7.5, color=PALETTE["text"])
ax5.axvline(return_rate.mean(), color=PALETTE["accent4"],
            linewidth=1.2, linestyle="--", alpha=0.7)
ax5.text(return_rate.mean() + 0.1, -0.6, "avg",
         fontsize=7, color=PALETTE["accent4"])
style_ax(ax5, "Return Rate by Category (%)", "Return Rate (%)")
ax5.set_xlim(0, return_rate.max() * 1.25)
ax5.grid(axis="x", alpha=0.4); ax5.grid(axis="y", alpha=0)

# ── Panel 6 : Price Distribution (violin) ───────────────
ax6 = fig.add_subplot(gs[1, 2])
top_cats = rev_by_cat.head(4).index.tolist()
sub = df[df["category"].isin(top_cats)]
parts = ax6.violinplot(
    [sub[sub["category"] == c]["product_price"].values for c in top_cats],
    positions=range(len(top_cats)), showmedians=True,
    showextrema=False
)
for i, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(CAT_COLORS[i]); pc.set_alpha(0.65)
parts["cmedians"].set_color(PALETTE["text"]); parts["cmedians"].set_linewidth(1.8)
ax6.set_xticks(range(len(top_cats)))
ax6.set_xticklabels([c.split()[0] for c in top_cats], fontsize=8)
style_ax(ax6, "Price Distribution (Top 4 Categories)",
         "Category", "Product Price (₹)")

# ── Panel 7 : Rating Distribution (bar) ─────────────────
ax7 = fig.add_subplot(gs[2, 0])
rating_vals = sorted(df["rating"].unique())
counts      = [df[df["rating"] == r].shape[0] for r in rating_vals]
bar_cols    = [PALETTE["accent2"] if r < 3 else
               PALETTE["accent4"] if r < 4 else
               PALETTE["accent3"] for r in rating_vals]
ax7.bar([str(r) for r in rating_vals], counts, color=bar_cols,
        edgecolor="none", width=0.6)
style_ax(ax7, "Customer Rating Distribution",
         "Rating", "Number of Orders")
legend_patches = [
    mpatches.Patch(color=PALETTE["accent2"], label="< 3.0 (Poor)"),
    mpatches.Patch(color=PALETTE["accent4"], label="3.0–4.0 (OK)"),
    mpatches.Patch(color=PALETTE["accent3"], label="> 4.0 (Good)"),
]
ax7.legend(handles=legend_patches, fontsize=7, frameon=False,
           labelcolor=PALETTE["text"])

# ── Panel 8 : Discount vs Revenue (scatter) ─────────────
ax8 = fig.add_subplot(gs[2, 1])
sample = df.sample(400, random_state=1)
sc = ax8.scatter(sample["discount_pct"], sample["revenue"],
                 c=sample["rating"], cmap="plasma",
                 alpha=0.55, s=22, edgecolors="none")
cbar = plt.colorbar(sc, ax=ax8, pad=0.02)
cbar.ax.yaxis.set_tick_params(color=PALETTE["subtext"])
cbar.set_label("Rating", color=PALETTE["subtext"], fontsize=8)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["subtext"])
cbar.outline.set_edgecolor(PALETTE["grid"])
style_ax(ax8, "Discount % vs Revenue (coloured by Rating)",
         "Discount (%)", "Revenue (₹)")

# ── Panel 9 : Cleaning summary stats ────────────────────
ax9 = fig.add_subplot(gs[2, 2])
ax9.set_xlim(0, 1); ax9.set_ylim(0, 1)
ax9.axis("off")
ax9.set_facecolor(PALETTE["panel"])

stats = [
    ("Raw rows",        f"{RAW_SHAPE[0]:,}"),
    ("Clean rows",      f"{CLEAN_SHAPE[0]:,}"),
    ("Duplicates ↓",    f"{removed}"),
    ("Missing filled",  f"{null_price + null_rating + null_region}"),
    ("Outliers ↓",      "25"),
    ("Features added",  "4"),
    ("Total Revenue",   f"₹{df['revenue'].sum()/1e6:.1f}M"),
    ("Avg Order Value", f"₹{df['revenue'].mean():.0f}"),
    ("Return Rate",     f"{df['return_flag'].mean()*100:.1f}%"),
    ("Avg Rating",      f"{df['rating'].mean():.2f} / 5"),
]

ax9.text(0.5, 0.97, "Key Statistics", ha="center", va="top",
         fontsize=10, fontweight="bold", color=PALETTE["text"])

row_h = 0.085
for i, (label, val) in enumerate(stats):
    y = 0.87 - i * row_h
    bg_color = PALETTE["bg"] if i % 2 == 0 else PALETTE["panel"]
    rect = mpatches.FancyBboxPatch((0.02, y - 0.032), 0.96, 0.068,
                                    boxstyle="round,pad=0.005",
                                    facecolor=bg_color, edgecolor="none")
    ax9.add_patch(rect)
    ax9.text(0.08, y + 0.001, label, va="center", fontsize=8.5,
             color=PALETTE["subtext"])
    ax9.text(0.92, y + 0.001, val, va="center", ha="right", fontsize=8.5,
             fontweight="bold", color=PALETTE["accent3"])

out_path = "/mnt/user-data/outputs/ecommerce_dashboard.png"
fig.savefig(out_path, dpi=160, bbox_inches="tight",
            facecolor=PALETTE["bg"])
print(f"\nDashboard saved → {out_path}")
