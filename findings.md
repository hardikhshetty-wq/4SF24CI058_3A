# Findings and validation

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
