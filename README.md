# Google Play Store — Exploratory Data Analysis & Feature Engineering

**Assignment:** EDA and Feature Engineering | **Repository:** 4SF24CI058_3A

## Project overview
This project explores a historical snapshot of Google Play Store listings to understand app popularity, pricing, ratings, category composition, app size, and update activity. It demonstrates data-quality auditing, cleaning, visualization, and reproducible feature engineering in Python.

**Dataset source:** [Instructor-provided Google Play Store CSV](https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv). The original CSV is included unchanged. Each record represents an app listing, rather than a verified unique package.

## Dataset attributes

| Attribute | Meaning |
|---|---|
| App | App title |
| Category | Play Store category |
| Rating | User star rating (1–5, missing if unavailable) |
| Reviews | Number of reviews |
| Size | App download size (converted to decimal MB during cleaning) |
| Installs | Reported install threshold, not exact installs |
| Type | Free or paid |
| Price | Listed price in USD |
| Content Rating | Intended audience |
| Genres | One or more semicolon-separated genres |
| Last Updated | Most recent update date in snapshot |
| Current Ver | Listed app version |
| Android Ver | Supported Android version |

## Methodology
1. Inspect head, shape, dtypes, memory, summary statistics and missingness.
2. Remove exact duplicates and the single malformed shifted record; convert numeric and date columns; standardize price-based Type and missing version labels.
3. Explore distributions, category counts, pricing differences, popularity, correlations, update years, and potential outliers using nine plots.
4. Engineer row-level features and validate their ranges, types and missingness.
5. Export processed data and computed findings.

Missing ratings and device-dependent sizes are retained as missing because replacing them with averages would distort the data. Distinct app titles that recur are retained when other fields differ, since no package identifier is provided. IQR flags are inspected, not automatically deleted: substantial installs and reviews are plausible, and the dominance of free apps makes the IQR for price zero.

## Engineered features

| Feature | Logic and usefulness |
|---|---|
| Update_Year | Calendar year; compare update cohorts |
| Update_Month | Calendar month; explore seasonal update patterns |
| Update_Weekday | Weekday name; examine update scheduling |
| Days_Since_Update | Days from last update to the latest observed snapshot date; maintenance recency |
| Log_Reviews | log(1 + review count); compress skewed popularity |
| Log_Installs | log(1 + installation threshold); compress skewed distribution |
| Review_to_Install_Lower_Bound | Reviews divided by install threshold; approximate engagement proxy, not true rate; undefined for zero installs |
| Is_Paid | 1 for nonzero price; compact binary pricing representation |
| Genre_Count | Number of semicolon-separated genres; genre breadth |
| Primary_Genre | First listed genre; simplified segmentation |
| Size_Known | 1 when a numeric app size is supplied; distinguishes availability of size |
| Minimum_Android_Major | Leading Android major version when available; compatibility indicator |
| Install_Tier | Niche (0–999), Emerging (1k–99,999), Established (100k–9,999,999), Mass market (10m+) |
| Price_Band | Free ($0), Budget (>$0–$2), Midrange (>$2–$10), Premium (>$10) |

Features use only information in the snapshot and do not use target-based group averages. There is no predictive target in this assignment. For a future install prediction, exclude features that derive directly from installs and ensure review counts are available at prediction time; use an explicit prediction cutoff for recency rather than calculating the reference date from held-out data. For ratings prediction, avoid future information and use data available at the prediction timestamp.

## Key findings and validation
1. The cleaned snapshot contains 10,357 listings in 33 categories; FAMILY is the largest (1,943 listings).
2. Ratings cluster toward the high end: mean 4.19, median 4.30; 78.1% of observed ratings are at least four.
3. Rating is missing for 1,465 listings (14.1%); these are retained rather than imputing a score.
4. Free apps account for 92.6% of listings (9,592), versus 765 paid listings.
5. Median install lower bound is 100,000 for free listings and 1,000 for paid listings; this is descriptive, not causal.
6. Median rating is 4.30 for free and 4.40 for paid listings, based on observed ratings.
7. Reviews are right-skewed: median 1,680, mean 405,905, maximum 78,158,306; log scaling exposes small and large apps.
8. Spearman correlation of reviews and install lower bounds is 0.97, consistent with popular apps receiving more reviews.
9. Median known app size is 13.0 MB; 1,526 listings have unknown or device-dependent sizes.
10. The IQR rule flags 765 prices because most listings are free; paid prices are not automatically invalid (maximum USD 400.00).
11. 66.9% of listings were last updated in 2018; the dataset represents an old snapshot, not today's market.
12. Spearman correlation of rating and installs is 0.06; high popularity does not guarantee a higher rating.

Original shape: (10841, 13); original memory: 7,638,444 bytes. Exact duplicates removed: 483; malformed rows removed: 1; numeric/date-invalid rows removed: 0. Final shape: (10357, 27). Snapshot reference date: 2018-08-08.

Feature missing counts:

- Update_Year: 0 (int32)
- Update_Month: 0 (int32)
- Update_Weekday: 0 (object)
- Days_Since_Update: 0 (int64)
- Log_Reviews: 0 (float64)
- Log_Installs: 0 (float64)
- Review_to_Install_Lower_Bound: 15 (float64)
- Is_Paid: 0 (int8)
- Genre_Count: 0 (int16)
- Primary_Genre: 0 (object)
- Size_Known: 0 (int8)
- Minimum_Android_Major: 1,223 (Int64)
- Install_Tier: 0 (category)
- Price_Band: 0 (category)

Outlier counts (IQR): {'Reviews': 1870, 'Installs': 2566, 'Price': 765, 'Size': 582, 'Rating': 495}

The missing engineered review/installation ratios occur where install thresholds are zero. Missing minimum Android versions occur when the exact version is unknown or varies by device. Numerical features passed range and consistency checks.

## Selected visuals

![Distributions](figures/02_distributions.png)

![Pricing comparisons](figures/04_pricing.png)

![Popularity](figures/05_popularity.png)

![Multivariate correlations](figures/06_correlations.png)

![Category and pricing breakdown](figures/07_category_type_rating.png)

## Files and reproduction

- `analysis.py`: executable, commented analysis and feature engineering script.
- `googleplaystore.csv`: untouched original dataset.
- `googleplaystore_processed.csv`: processed dataset.
- `findings.md`: computed observations, cleaning metrics and feature validation.
- `figures/`: nine visualizations generated by the script.
- `requirements.txt`: Python dependencies.

Install Python 3.10+ and run from the project folder:

```bash
python -m pip install -r requirements.txt
python analysis.py
```

The script regenerates the processed CSV, findings and figures using relative paths. No API keys or internet access are required after downloading the project.

## Conclusion and limitations

The dataset is a historical snapshot (latest recorded update August 8, 2018); it cannot describe the contemporary marketplace. Install counts are coarse lower bounds, category sizes differ, app titles are not unique identifiers, ratings may be selectively missing, and correlations do not establish causality. Free apps dominate the sample and have substantially higher median installation thresholds than paid apps, while review counts and installations are strongly associated. Engineered variables make popularity easier to visualize, provide meaningful pricing and install segments, and expose maintenance recency and device compatibility without inventing unavailable ratings or sizes.
