<!-- Written by scripts/evaluate.py. Do not edit. -->

Changed objects: 8 moved (7 observable), 5 new (4 observable), 4 removed (3 observable).

Observable means: at least 400 true-mask pixels in at least 3 keyframes. For new and removed objects, also 30% of the place seen in the other visit.

## Changes between the visits

| Masks | Matcher | Moved, found again | Moved, but called unchanged | Wrong pairs | New, correct | New, false | Gone, correct | Gone, false | Unchanged, reported as changed |
|---|---|---|---|---|---|---|---|---|---|
| true masks | Geometry | 3 of 8 | 1 | 0 | 4 of 5 | 2 | 3 of 4 | 2 | 1 |
| true masks | Geometry + label | 2 of 8 | 1 | 6 | 4 of 5 | 2 | 1 of 4 | 2 | 1 |
| true masks | Geometry + appearance | 6 of 8 | 1 | 1 | 4 of 5 | 0 | 2 of 4 | 0 | 1 |
| YOLOE masks | Geometry | 3 of 8 | 1 | 3 | 4 of 5 | 7 | 3 of 4 | 6 | 2 |
| YOLOE masks | Geometry + label | 4 of 8 | 1 | 8 | 4 of 5 | 1 | 1 of 4 | 0 | 3 |
| YOLOE masks | Geometry + appearance | 6 of 8 | 1 | 8 | 4 of 5 | 1 | 2 of 4 | 0 | 2 |

### The same with the measured change list

The cross-check of the dataset's list against its own masks and depth found: Picture c is listed as moved, but shifted by only 1 cm; Picture d is not listed as changed, but moved by 0.36 m. This table uses the measured list.

| Masks | Matcher | Moved, found again | Moved, but called unchanged | Wrong pairs | Unchanged, reported as changed |
|---|---|---|---|---|---|
| true masks | Geometry | 4 of 8 | 0 | 0 | 0 |
| true masks | Geometry + label | 2 of 8 | 0 | 6 | 1 |
| true masks | Geometry + appearance | 7 of 8 | 0 | 1 | 0 |
| YOLOE masks | Geometry | 4 of 8 | 0 | 3 | 1 |
| YOLOE masks | Geometry + label | 5 of 8 | 0 | 8 | 2 |
| YOLOE masks | Geometry + appearance | 7 of 8 | 0 | 8 | 1 |

## Object maps of each visit

| Masks | Matcher | Map objects (visit 1 / 2) | True objects covered | Duplicates | Separate parts | Wrongly merged |
|---|---|---|---|---|---|---|
| true masks | Geometry | 54 / 54 | 53 / 53 | 1 / 0 | 0 / 1 | 1 / 1 |
| true masks | Geometry + label | 56 / 56 | 53 / 53 | 3 / 2 | 0 / 1 | 0 / 0 |
| true masks | Geometry + appearance | 54 / 54 | 53 / 53 | 1 / 0 | 0 / 1 | 1 / 1 |
| YOLOE masks | Geometry | 86 / 82 | 40 / 39 | 34 / 24 | 12 / 13 | 1 / 0 |
| YOLOE masks | Geometry + label | 88 / 83 | 40 / 40 | 36 / 21 | 12 / 16 | 0 / 0 |
| YOLOE masks | Geometry + appearance | 86 / 84 | 40 / 40 | 34 / 25 | 12 / 13 | 1 / 0 |

## Moved objects and their lookalikes

| Moved object | Most similar other object (true masks) | Similarity to itself, true masks | to the best other object | Similarity to itself, YOLOE masks | to the best other object |
|---|---|---|---|---|---|
| Chair b | Chair a | 0.978 | 0.970 | 0.983 | 0.971 |
| Chair a | Chair b | 0.961 | 0.971 | 0.958 | 0.975 |
| Cup c | Plate c | 0.980 | 0.946 | 0.974 | 0.912 |
| Floor Lamp a | Bed table a | 0.968 | 0.843 | 0.975 | 0.815 |
| Sofa a | Coffee table a | 0.941 | 0.878 | 0.959 | 0.873 |
| Picture f | Picture d | 0.949 | 0.964 | 0.954 | 0.966 |
| Picture d | Picture f | 0.985 | 0.973 | 0.987 | 0.975 |

## Every changed object, true masks

| Object | Truth | Shift | Observable | Geometry | Geometry + label | Geometry + appearance |
|---|---|---|---|---|---|---|
| Chair b | moved | 0.06 m | yes | re-identified as moved (0.89) | wrong pair with Chair a (0.73) | re-identified as moved (0.98) |
| Chair a | moved | 0.33 m | yes | re-identified as moved (0.34) | wrong pair with Chair b (0.77) | re-identified as moved (0.96) |
| Cup c | moved | 0.20 m | yes | re-identified as moved (0.60) | not paired: gone in map 1, paired with another object in map 2 | re-identified as moved (0.98) |
| Plate c | moved | 0.20 m | no | not in map 1 | not in map 1 | not in map 1 |
| Picture c | moved | 0.01 m | yes | paired, but called unchanged (1.00) | paired, but called unchanged (1.00) | paired, but called unchanged (1.00) |
| Floor Lamp a | moved | 2.60 m | yes | not paired: gone in map 1, new in map 2 | re-identified as moved (0.89) | re-identified as moved (0.94) |
| Sofa a | moved | 1.86 m | yes | not paired: gone in map 1, new in map 2 | re-identified as moved (0.86) | re-identified as moved (0.92) |
| Picture f | moved | 0.56 m | yes | not paired: not re-observed (old place seen again, a surface is still there) in map 1, not re-observed (place was seen in visit 1, a surface was already there) in map 2 | wrong pair with Picture d (0.75) | re-identified as moved (0.94) |
| Bed b | new |  | no | not re-observed (newly observed area (occluded in visit 1)) | wrong pair with Bed a (0.69) | wrong pair with Bed a (0.93) |
| Office Chair base a | new |  | yes | new | new | new |
| Table b | new |  | yes | new | new | new |
| Laptop a | new |  | yes | new | new | new |
| Coffee Machine a | new |  | yes | new | new | new |
| Cup b | removed |  | yes | gone | wrong pair with Cup c (0.95) | gone |
| Plate a | removed |  | no | not in map 1 | not in map 1 | not in map 1 |
| Journal b | removed |  | yes | gone | gone | gone |
| Bed a | removed |  | yes | gone | wrong pair with Bed b (0.69) | wrong pair with Bed b (0.93) |
| Picture d | moved, not listed | 0.36 m | yes | re-identified as moved (0.28) | wrong pair with Picture f (0.55) | re-identified as moved (0.98) |

## Every changed object, YOLOE masks

| Object | Truth | Shift | Observable | Geometry | Geometry + label | Geometry + appearance |
|---|---|---|---|---|---|---|
| Chair b | moved | 0.06 m | yes | re-identified as moved (0.90) | wrong pair with a mask over several objects (0.89) | re-identified as moved (0.98) |
| Chair a | moved | 0.33 m | yes | re-identified as moved (0.33) | wrong pair with Chair b (0.96) | re-identified as moved (0.95) |
| Cup c | moved | 0.20 m | yes | re-identified as moved (0.53) | re-identified as moved (0.96) | re-identified as moved (0.97) |
| Plate c | moved | 0.20 m | no | not in map 1 or map 2 | not in map 1 or map 2 | not in map 1 or map 2 |
| Picture c | moved | 0.01 m | yes | paired, but called unchanged (1.00) | paired, but called unchanged (1.00) | paired, but called unchanged (1.00) |
| Floor Lamp a | moved | 2.60 m | yes | wrong pair with Sofa a (0.25) | re-identified as moved (0.97) | re-identified as moved (0.95) |
| Sofa a | moved | 1.86 m | yes | not paired: gone in map 1, new in map 2 | re-identified as moved (0.94) | re-identified as moved (0.94) |
| Picture f | moved | 0.56 m | yes | not paired: not re-observed (old place seen again, a surface is still there) in map 1, not re-observed (place was seen in visit 1, a surface was already there) in map 2 | re-identified as moved (0.98) | re-identified as moved (0.95) |
| Bed b | new |  | no | not re-observed (newly observed area (occluded in visit 1)) | wrong pair with Bed a (0.77) | wrong pair with Bed a (0.94) |
| Office Chair base a | new |  | yes | new | new | new |
| Table b | new |  | yes | new | new | new |
| Laptop a | new |  | yes | new | new | new |
| Coffee Machine a | new |  | yes | new | new | new |
| Cup b | removed |  | yes | gone | gone | gone |
| Plate a | removed |  | no | not in map 1 | not in map 1 | not in map 1 |
| Journal b | removed |  | yes | gone | wrong pair with Journal c (0.96) | gone |
| Bed a | removed |  | yes | gone | wrong pair with Bed b (0.77) | wrong pair with Bed b (0.94) |
| Picture d | moved, not listed | 0.36 m | yes | re-identified as moved (0.27) | re-identified as moved (1.00) | re-identified as moved (0.98) |
