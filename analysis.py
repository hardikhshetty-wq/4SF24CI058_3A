"""Google Play Store EDA and feature engineering.

Run: python analysis.py
Input: googleplaystore.csv in this directory.
Outputs: googleplaystore_processed.csv, findings.md and figures/*.png.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
raw = pd.read_csv(ROOT / "googleplaystore.csv")

# 1. Dataset understanding and quality audit
print("Original shape:", raw.shape)
print("Memory (bytes):", raw.memory_usage(deep=True).sum())
print(raw.head().to_string(index=False))
raw.info()
print("Missing values:\n", raw.isna().sum())
print("Exact duplicates:", raw.duplicated().sum())
print("Repeated app names:", raw.App.duplicated().sum())
print("Category labels:", sorted(raw.Category.unique()))
print("Type labels:", raw.Type.value_counts(dropna=False))
print("Invalid ratings:", raw.loc[raw.Rating.notna() & ~raw.Rating.between(1, 5), ['App','Rating']])
print("Raw categorical summary:\n", raw.describe(include='object').T)

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close()

plt.figure(figsize=(10,4))
(raw.isna().mean().mul(100).sort_values(ascending=False)).plot.bar(color="#457B9D")
plt.ylabel("Missing (%)")
plt.title("Missing values in original data")
save("01_missing")

# 2. Cleaning: the malformed, shifted row has invalid category and rating.
df = raw.drop_duplicates().copy()
exact_removed = len(raw) - len(df)
bad = ~df.Category.str.fullmatch(r"[A-Z_]+", na=False) | (df.Rating.notna() & ~df.Rating.between(1,5))
invalid_removed = int(bad.sum())
df = df.loc[~bad].copy()
# Preserve unknown rating/size rather than invent values or erase unrated apps.
for col in ['App','Category','Type','Content Rating','Genres','Current Ver','Android Ver']:
    df[col] = df[col].str.strip()
df['Reviews'] = pd.to_numeric(df.Reviews, errors='coerce')
df['Installs'] = pd.to_numeric(df.Installs.str.replace(r'[,\+]', '', regex=True), errors='coerce')
df['Price'] = pd.to_numeric(df.Price.str.replace('$','',regex=False), errors='coerce')
# Convert size to decimal MB; k = thousand bytes, M = million bytes.
size = df.Size.str.extract(r'^([\d.]+)([Mk])$')
df['Size'] = pd.to_numeric(size[0], errors='coerce') * size[1].map({'M':1.0,'k':0.001})
df['Last Updated'] = pd.to_datetime(df['Last Updated'],format='%B %d, %Y',errors='coerce')
# Drop impossible numeric values; preserve valid extreme popularity values.
valid = df.Reviews.ge(0) & df.Installs.ge(0) & df.Price.ge(0) & df['Last Updated'].notna()
numeric_removed = int((~valid).sum())
df = df.loc[valid].copy()
# The listed price determines free/paid, resolving missing or inconsistent Type.
df['Type'] = np.where(df.Price.gt(0),'Paid','Free')
for col in ['Content Rating','Current Ver','Android Ver']:
    df[col] = df[col].fillna('Unknown')
# Repeated names are not guaranteed identical apps. Retain non-identical
# listings because no unique package identifier is supplied.
df = df.reset_index(drop=True)
print("Cleaning totals:", exact_removed, invalid_removed, numeric_removed)
print("Clean shape:", df.shape)
print("Clean missing:\n", df.isna().sum())
print("Numerical summary:\n", df.describe().T)
print("Categorical summary:\n", df.select_dtypes(include='object').describe().T)
assert df.Rating.dropna().between(1,5).all()
assert df[['Reviews','Installs','Price']].ge(0).all().all()
assert df['Size'].dropna().gt(0).all()
assert df.Type.isin(['Free','Paid']).all()

# Outlier audit using the IQR rule; retained because large apps and premium
# prices are legitimate observations, not proven mistakes.
outliers = {}
for col in ['Reviews','Installs','Price','Size','Rating']:
    s = df[col].dropna()
    q1,q3 = s.quantile([.25,.75])
    iqr = q3-q1
    outliers[col] = int(((s < q1-1.5*iqr)|(s > q3+1.5*iqr)).sum())
print("IQR flagged counts:", outliers)

# 3. Exploratory analysis: univariate, bivariate and multivariate.
fig, axs = plt.subplots(2,3,figsize=(14,8))
for ax,col in zip(axs.flat,['Rating','Reviews','Installs','Price','Size']):
    s = df[col].dropna()
    transformed = col in ['Reviews','Installs','Price']
    sns.histplot(np.log1p(s) if transformed else s, ax=ax, bins=30)
    ax.set(xlabel=f'log(1 + {col})' if transformed else col,title=f'{col} distribution')
df.Type.value_counts().plot.bar(ax=axs.flat[5],color=['#457B9D','#E76F51'])
axs.flat[5].set_title('Free vs paid listings')
save("02_distributions")
plt.figure(figsize=(11,6))
df.Category.value_counts().head(15).sort_values().plot.barh()
plt.xlabel("Listings"); plt.title("Top 15 categories by listing count")
save("03_categories")
fig, axs = plt.subplots(1,2,figsize=(12,5))
sns.boxplot(data=df,x='Type',y='Rating',ax=axs[0])
axs[0].set_title('Rating by pricing type')
sns.boxplot(data=df.assign(Log_installs=np.log1p(df.Installs)),x='Type',y='Log_installs',ax=axs[1])
axs[1].set_title('Install lower-bound by pricing type')
save("04_pricing")
plot_df=df.assign(Log_reviews=np.log1p(df.Reviews),Log_installs=np.log1p(df.Installs))
plt.figure(figsize=(8,6))
sns.scatterplot(data=plot_df,x='Log_installs',y='Log_reviews',hue='Type',alpha=.35,s=20)
plt.title('Reviews and install lower bounds by pricing type')
save("05_popularity")
plt.figure(figsize=(8,6))
cor = df[['Rating','Reviews','Installs','Price','Size']].corr(method='spearman')
sns.heatmap(cor,annot=True,fmt='.2f',center=0,cmap='vlag',vmin=-1,vmax=1)
plt.title('Spearman correlation (pairwise complete records)')
save("06_correlations")
plt.figure(figsize=(12,6))
top=df.Category.value_counts().head(8).index
sns.boxplot(data=df[df.Category.isin(top)],x='Rating',y='Category',order=top,hue='Type')
plt.title('Rating distribution by category and pricing type')
save("07_category_type_rating")
plt.figure(figsize=(9,4))
df['Last Updated'].dt.year.value_counts().sort_index().plot.bar()
plt.ylabel("Listings");plt.title("Last update year (snapshot)")
save("08_update_year")
fig,axs=plt.subplots(1,2,figsize=(11,4))
sns.boxplot(x=np.log1p(df.Reviews),ax=axs[0]);axs[0].set_xlabel('log(1+Reviews)')
sns.boxplot(x=df.Price,ax=axs[1]);axs[1].set_xlabel('Price (USD)')
fig.suptitle('Outlier exploration')
save("09_outliers")

# 4. Feature engineering: row-local features, no fitted target aggregates.
# Use the latest observed update date, not the current date, for snapshot age.
snapshot = df['Last Updated'].max()
df['Update_Year'] = df['Last Updated'].dt.year
df['Update_Month'] = df['Last Updated'].dt.month
df['Update_Weekday'] = df['Last Updated'].dt.day_name()
df['Days_Since_Update'] = (snapshot-df['Last Updated']).dt.days
df['Log_Reviews'] = np.log1p(df.Reviews)
df['Log_Installs'] = np.log1p(df.Installs)
df['Review_to_Install_Lower_Bound'] = df.Reviews.div(df.Installs.where(df.Installs.gt(0)))
df['Is_Paid'] = df.Price.gt(0).astype('int8')
df['Genre_Count'] = df.Genres.str.split(';').str.len().astype('int16')
df['Primary_Genre'] = df.Genres.str.split(';').str[0]
df['Size_Known'] = df.Size.notna().astype('int8')
df['Minimum_Android_Major'] = pd.to_numeric(df['Android Ver'].str.extract(r'^(\d+)')[0],errors='coerce').astype('Int64')
df['Install_Tier'] = pd.cut(df.Installs,[-1,999,99999,9999999,np.inf],labels=['Niche','Emerging','Established','Mass market'])
df['Price_Band'] = pd.cut(df.Price,[-1,0,2,10,np.inf],labels=['Free','Budget','Midrange','Premium'])
new = list(df.columns[raw.shape[1]:])
print("Feature validation:\n",pd.DataFrame({'dtype':df[new].dtypes.astype(str),'missing':df[new].isna().sum()}))
print(df[new].head().to_string(index=False))
assert len(new) >= 10
assert df.Days_Since_Update.ge(0).all()
assert df.Genre_Count.ge(1).all()
assert df.Is_Paid.eq(df.Type.eq('Paid')).all()
assert df.Install_Tier.notna().all() and df.Price_Band.notna().all()
assert np.isfinite(df[['Log_Reviews','Log_Installs']]).all().all()
assert df.Review_to_Install_Lower_Bound.dropna().ge(0).all()

# 5. Compute evidence-based findings and write a reproducible report.
rated=df.Rating.dropna()
cat=df.Category.value_counts()
paid=df[df.Type=='Paid'];free=df[df.Type=='Free']
insights=[
 f"The cleaned snapshot contains {len(df):,} listings in {df.Category.nunique()} categories; {cat.index[0]} is the largest ({cat.iloc[0]:,} listings).",
 f"Ratings cluster toward the high end: mean {rated.mean():.2f}, median {rated.median():.2f}; {(rated>=4).mean():.1%} of observed ratings are at least four.",
 f"Rating is missing for {df.Rating.isna().sum():,} listings ({df.Rating.isna().mean():.1%}); these are retained rather than imputing a score.",
 f"Free apps account for {len(free)/len(df):.1%} of listings ({len(free):,}), versus {len(paid):,} paid listings.",
 f"Median install lower bound is {free.Installs.median():,.0f} for free listings and {paid.Installs.median():,.0f} for paid listings; this is descriptive, not causal.",
 f"Median rating is {free.Rating.median():.2f} for free and {paid.Rating.median():.2f} for paid listings, based on observed ratings.",
 f"Reviews are right-skewed: median {df.Reviews.median():,.0f}, mean {df.Reviews.mean():,.0f}, maximum {df.Reviews.max():,.0f}; log scaling exposes small and large apps.",
 f"Spearman correlation of reviews and install lower bounds is {cor.loc['Reviews','Installs']:.2f}, consistent with popular apps receiving more reviews.",
 f"Median known app size is {df.Size.median():.1f} MB; {df.Size.isna().sum():,} listings have unknown or device-dependent sizes.",
 f"The IQR rule flags {outliers['Price']:,} prices because most listings are free; paid prices are not automatically invalid (maximum USD {df.Price.max():.2f}).",
 f"{(df.Update_Year==2018).mean():.1%} of listings were last updated in 2018; the dataset represents an old snapshot, not today's market.",
 f"Spearman correlation of rating and installs is {cor.loc['Rating','Installs']:.2f}; high popularity does not guarantee a higher rating."
]
report = "# Findings and validation\n\n" + "\n".join(f"{i}. {v}" for i,v in enumerate(insights,1))
report += f"\n\nOriginal shape: {raw.shape}; original memory: {raw.memory_usage(deep=True).sum():,} bytes. Exact duplicates removed: {exact_removed}; malformed rows removed: {invalid_removed}; numeric/date-invalid rows removed: {numeric_removed}. Final shape: {df.shape}. Snapshot reference date: {snapshot.date()}.\n"
report += "\nFeature missing counts:\n\n" + "\n".join(f"- {c}: {df[c].isna().sum():,} ({df[c].dtype})" for c in new)
report += "\n\nOutlier counts (IQR): " + str(outliers) + "\n"
(ROOT/'findings.md').write_text(report,encoding='utf-8')
df.to_csv(ROOT/'googleplaystore_processed.csv',index=False)
print(report)
