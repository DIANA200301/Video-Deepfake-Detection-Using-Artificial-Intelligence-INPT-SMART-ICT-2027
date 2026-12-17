# Celeb-DF · inventory and decode coverage

1203 paths, 795 fake (66.08%), 408 real.

Decode status {'ok': 1203}

development (1103) {'Celeb-real': 150, 'Celeb-synthesis': 733, 'YouTube-real': 220}

test (100) {'Celeb-real': 8, 'Celeb-synthesis': 62, 'YouTube-real': 30}

Only successful decodes contribute below. Duration uses decoded frames / FPS.

|Measure|N|Min|Median|Mean|Max|
|---|---|---|---|---|---|
|fps|1203|29.868|30.000|30.000|30.000|
|seconds|1203|3.500|13.667|13.530|24.667|
|decoded|1203|105.000|410.000|405.884|740.000|
|width|1203|354.000|894.000|830.504|974.000|
|height|1203|440.000|500.000|499.594|500.000|
|bytes|1203|467428.000|1613829.000|1800182.006|5991748.000|

![Distributions](class_distribution.png)

Distinct SHA-256 values 1203. Duplicate groups 0.
Shared celebrity IDs 14. Shared candidate clip keys 6.

Resolution counts and link diagnostics are in dataset_statistics.json.

See execution.log for unit and integration test results.
