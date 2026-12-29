# Results

**Question:** does open-vocabulary appearance recognise moved objects better than geometry alone, or geometry plus class labels?

**Answer, on one simulated apartment:** yes for finding moved objects again, no for avoiding wrong pairs. With detected (YOLOE) masks, appearance found 6 of the 8 listed moved objects again, labels 4 and geometry 3. Appearance and labels both made 8 wrong pairs. With true masks, appearance found 6 and made 1 wrong pair, while labels found 2 and made 6.

Eight moved objects are too few for percentages or general claims.

## Setup

- **Data:** the simulated apartment of Schmid et al. (Panoptic Multi-TSDFs), two visits, 332 and 338 keyframes.
- **True camera poses are used here, not SLAM.** vS-Graphs could not track this dataset. Consecutive frames turn by up to 47 degrees, and in 9 pairs of visit 1 and 4 pairs of visit 2 fewer than 30 features match correctly. Three camera files were tried on both visits, and every run broke into 11 to 16 separate maps. The live combination with vS-Graphs was tested on a real recording instead, see [below](#live-with-vs-graphs-on-a-real-recording).
- **Matchers:** *geometry* uses 3D overlap and position. *Geometry + label* adds the class label voted over all views. *Geometry + appearance* adds the SigLIP 2 descriptor instead. Everything else is identical, and all three run on the same saved keyframes, masks and descriptors.
- **Masks:** *true masks* come from the dataset and isolate matching from detection. Their IDs only cut out masks and score results. *YOLOE masks* are the realistic case.
- **Thresholds** were chosen with visit 1 and the TUM recording only and frozen in commit `960d419`, before visit 2 was processed. `evaluate.py` checks that neither the settings nor the matching code changed since then.

## Changes between the visits

<!-- changes-table -->
| Masks | Matcher | Moved, found again | Moved, but called unchanged | Wrong pairs | New, correct | New, false | Gone, correct | Gone, false | Unchanged, reported as changed |
|---|---|---|---|---|---|---|---|---|---|
| true masks | Geometry | 3 of 8 | 1 | 0 | 4 of 5 | 2 | 3 of 4 | 2 | 1 |
| true masks | Geometry + label | 2 of 8 | 1 | 6 | 4 of 5 | 2 | 1 of 4 | 2 | 1 |
| true masks | Geometry + appearance | 6 of 8 | 1 | 1 | 4 of 5 | 0 | 2 of 4 | 0 | 1 |
| YOLOE masks | Geometry | 3 of 8 | 1 | 3 | 4 of 5 | 7 | 3 of 4 | 6 | 2 |
| YOLOE masks | Geometry + label | 4 of 8 | 1 | 8 | 4 of 5 | 1 | 1 of 4 | 0 | 3 |
| YOLOE masks | Geometry + appearance | 6 of 8 | 1 | 8 | 4 of 5 | 1 | 2 of 4 | 0 | 2 |
<!-- /changes-table -->

![Moved objects found again, and wrong pairs](../results/matchers.png)

How to read it:

- **Geometry cannot recognise an object that no longer overlaps its old place.** That follows from its definition and is no finding. The comparison of interest is label against appearance.
- A **wrong pair** links two different objects, or parts of them, and calls them the same one.
- With YOLOE masks one true object can be several map objects. A sofa with six pillows gives up to seven, and each can cause its own error. The table counts pairs, so it is stricter for YOLOE than for true masks.

### The dataset's change list has an error

The list of changes was cross-checked against the dataset's own masks and depth, before scoring. Picture c is listed as moved but shifted by 1 cm. Picture d is not listed but moved by 0.36 m, which is also visible in the images. The two names were probably swapped. The table above keeps the official list. This one uses the measured list:

<!-- measured-table -->
The cross-check of the dataset's list against its own masks and depth found: Picture c is listed as moved, but shifted by only 1 cm; Picture d is not listed as changed, but moved by 0.36 m. This table uses the measured list.

| Masks | Matcher | Moved, found again | Moved, but called unchanged | Wrong pairs | Unchanged, reported as changed |
|---|---|---|---|---|---|
| true masks | Geometry | 4 of 8 | 0 | 0 | 0 |
| true masks | Geometry + label | 2 of 8 | 0 | 6 | 1 |
| true masks | Geometry + appearance | 7 of 8 | 0 | 1 | 0 |
| YOLOE masks | Geometry | 4 of 8 | 0 | 3 | 1 |
| YOLOE masks | Geometry + label | 5 of 8 | 0 | 8 | 2 |
| YOLOE masks | Geometry + appearance | 7 of 8 | 0 | 8 | 1 |
<!-- /measured-table -->

### Every changed object

True masks. The number in brackets is the matching score.

<!-- objects-true -->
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
<!-- /objects-true -->

YOLOE masks:

<!-- objects-yoloe -->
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
<!-- /objects-yoloe -->

### Can appearance tell similar objects apart?

Not identical ones. The two chairs are the same model, and Pictures d and f hold the same print. This table compares each moved object with itself and with its best lookalike in visit 2:

<!-- lookalikes-table -->
| Moved object | Most similar other object (true masks) | Similarity to itself, true masks | to the best other object | Similarity to itself, YOLOE masks | to the best other object |
|---|---|---|---|---|---|
| Chair b | Chair a | 0.978 | 0.970 | 0.983 | 0.971 |
| Chair a | Chair b | 0.961 | 0.971 | 0.958 | 0.975 |
| Cup c | Plate c | 0.980 | 0.946 | 0.974 | 0.912 |
| Floor Lamp a | Bed table a | 0.968 | 0.843 | 0.975 | 0.815 |
| Sofa a | Coffee table a | 0.941 | 0.878 | 0.959 | 0.873 |
| Picture f | Picture d | 0.949 | 0.964 | 0.954 | 0.966 |
| Picture d | Picture f | 0.985 | 0.973 | 0.987 | 0.975 |
<!-- /lookalikes-table -->

Chair a and Picture f look more like their twin than like themselves. They were still paired correctly, because all matchers subtract a small penalty for distance and the true partner was closer. So for identical objects the result says "the nearest one", which happened to be right here. The label matcher has the same penalty, but its scores vary more between views, which outweighs it.

"Office Chair base a" and "Laptop a" each stand for two names on the dataset's list, because their parts share one ID in the images.

## Why the errors happened

Every wrong pair, false "new", false "gone" and false "moved" was looked at. The full list with labels, distances and scores is in [`results/evaluation.json`](../results/evaluation.json) under `changes`.

| Error | Matcher | Cause |
|---|---|---|
| Dark bed (Bed a) paired with the white bed (Bed b) that replaced it | label, appearance | **Matching.** Two different beds. The labels are equal and the descriptors are too similar (0.93, threshold 0.90). Three of the 8 wrong pairs of appearance with YOLOE masks are this bed and its pillows. |
| Chair a swapped with Chair b | label | **Matching.** Identical chairs, see the lookalikes above. |
| Picture f swapped with Picture d | label, true masks | **Matching.** Both frames hold the same print. |
| Cup b (removed) paired with Cup c (moved) | label, true masks | **Matching.** Identical cups. |
| Journal b (removed) paired with Journal c | label, YOLOE masks | **Matching.** Different journals, but both are "book". Appearance keeps them apart. |
| Pieces of the TV wall, the kitchen and a wall cabinet paired with each other | label (1 pair), appearance (3 pairs), YOLOE masks | **Detection.** The detector cuts built-in furniture into different pieces in each visit, and the white doors look alike. |
| A patch of the ceiling paired with a ceiling lamp | label, appearance, YOLOE masks | **Detection.** The patch was labelled "lamp". |
| Bedside lamp paired with a ceiling lamp | label, YOLOE masks | **Matching.** Both are "lamp". |
| Sofa pillow and floor lamp paired with each other | geometry, YOLOE masks | **Matching.** The lamp now stands where the sofa was, and geometry has nothing else to go by. |
| Books paired with a journal | appearance, YOLOE masks | **Detection.** The pile was labelled "printer" in visit 1. |
| Bedside lamp and table paired with an object without a true ID | geometry, appearance, YOLOE masks | **Detection.** In the dark corner one mask covers the lamp and the table together. The place is right. |
| Sofa and floor lamp reported as gone and new | geometry | **Expected.** They moved by 1.9 and 2.6 m, so nothing overlaps. |
| Picture f not found by geometry | geometry | **Visibility.** The wall behind it makes both places look occupied, so it is called "not re-observed" instead of gone. |
| Plate c and Plate a missing | all | **Visibility.** Both are large enough in only one keyframe. |
| Picture c called unchanged | all | **Truth.** It moved by 1 cm, see above. |

Outcomes checked by eye against the images: Picture d (moved, although not listed), Bed a and Bed b (two different beds), the bedside lamp (one mask over two objects), and the pictures and cups listed above.

## Object maps within one visit

<!-- maps-table -->
| Masks | Matcher | Map objects (visit 1 / 2) | True objects covered | Duplicates | Separate parts | Wrongly merged |
|---|---|---|---|---|---|---|
| true masks | Geometry | 54 / 54 | 53 / 53 | 1 / 0 | 0 / 1 | 1 / 1 |
| true masks | Geometry + label | 56 / 56 | 53 / 53 | 3 / 2 | 0 / 1 | 0 / 0 |
| true masks | Geometry + appearance | 54 / 54 | 53 / 53 | 1 / 0 | 0 / 1 | 1 / 1 |
| YOLOE masks | Geometry | 86 / 82 | 40 / 39 | 34 / 24 | 12 / 13 | 1 / 0 |
| YOLOE masks | Geometry + label | 88 / 83 | 40 / 40 | 36 / 21 | 12 / 16 | 0 / 0 |
| YOLOE masks | Geometry + appearance | 86 / 84 | 40 / 40 | 34 / 25 | 12 / 13 | 1 / 0 |
<!-- /maps-table -->

- **Duplicates** lie on the same surface as another map object of the same true object.
- **Separate parts** are other pieces of it, such as pillows, which the dataset counts as part of the sofa.
- With YOLOE masks many small duplicates remain, mostly books on the shelves and doors of the wall unit.

## Pose drift

The results above use perfect poses. To see what SLAM errors would do, smooth random drift was added to both visits, with 0.5 degrees of rotation per centimetre, the ratio measured for vS-Graphs on TUM. Five seeds per point, scored with the measured change list. Lines are means and bands show the lowest and highest seed.

![Effect of pose drift](../results/pose_noise.png)

**This is the main practical limit.** Up to 1 cm of drift changes little. At 2 cm, between 2 and 9 unchanged objects are wrongly reported as changed, and at 5 cm between 9 and 29. Appearance still finds the moved objects, but the "unchanged" test compares places and needs accurate poses.

<details><summary>All numbers</summary>

<!-- noise-table -->
| Masks | Matcher | Drift (cm) | Moved, found again | Wrong pairs | Unchanged, reported as changed |
|---|---|---|---|---|---|
| truth | geometry | 0 | 4 | 0 | 0 |
| truth | geometry | 1 | 4 | 0 | 0 to 2 |
| truth | geometry | 2 | 4 | 0 | 2 to 9 |
| truth | geometry | 5 | 3 to 5 | 1 to 9 | 10 to 29 |
| truth | geometry | 10 | 2 to 4 | 5 to 13 | 33 to 39 |
| truth | label | 0 | 2 | 6 | 1 |
| truth | label | 1 | 2 to 3 | 6 to 8 | 1 to 2 |
| truth | label | 2 | 2 to 3 | 5 to 8 | 3 to 9 |
| truth | label | 5 | 2 to 5 | 11 to 19 | 9 to 26 |
| truth | label | 10 | 2 to 5 | 23 to 31 | 26 to 34 |
| truth | appearance | 0 | 7 | 1 | 0 |
| truth | appearance | 1 | 7 | 1 to 2 | 0 to 2 |
| truth | appearance | 2 | 7 | 1 to 4 | 2 to 6 |
| truth | appearance | 5 | 6 to 7 | 4 to 12 | 9 to 27 |
| truth | appearance | 10 | 5 to 7 | 13 to 21 | 29 to 37 |
| yoloe | geometry | 0 | 4 | 3 | 1 |
| yoloe | geometry | 1 | 3 to 4 | 3 to 4 | 1 to 5 |
| yoloe | geometry | 2 | 4 | 4 to 8 | 3 to 7 |
| yoloe | geometry | 5 | 3 to 5 | 3 to 11 | 11 to 17 |
| yoloe | geometry | 10 | 2 to 5 | 10 to 19 | 23 to 25 |
| yoloe | label | 0 | 5 | 8 | 2 |
| yoloe | label | 1 | 5 to 7 | 7 to 8 | 3 to 5 |
| yoloe | label | 2 | 5 to 7 | 6 to 9 | 5 to 9 |
| yoloe | label | 5 | 4 to 7 | 14 to 17 | 9 to 21 |
| yoloe | label | 10 | 3 to 7 | 15 to 25 | 24 to 26 |
| yoloe | appearance | 0 | 7 | 8 | 1 |
| yoloe | appearance | 1 | 6 to 7 | 6 to 8 | 1 to 5 |
| yoloe | appearance | 2 | 7 | 5 to 7 | 4 to 8 |
| yoloe | appearance | 5 | 6 to 7 | 9 to 15 | 12 to 23 |
| yoloe | appearance | 10 | 5 to 7 | 12 to 24 | 24 to 26 |
<!-- /noise-table -->
</details>

## Text search

The queries run on the YOLOE map of visit 2. Results are ranked by similarity. The scores are not probabilities, and there is no "not found" answer: "a dog" returns an office chair.

<!-- queries-table -->
The first batch was written before any query was run. The second was added after it, to find the limits.

| Batch | Query | Kind | First correct rank | Best result (true object, similarity) | Second | Third |
|---|---|---|---|---|---|---|
| 1 | a floor lamp | name | 1 | lamp (Floor Lamp a, 0.143) | chair (several objects in one mask, 0.123) | lamp (Bed lamp b, 0.111) |
| 1 | a sofa | name | 1 | couch (Sofa a, 0.136) | pillow (Sofa a, 0.126) | pillow (Sofa a, 0.123) |
| 1 | a laptop | name | 1 | laptop (Laptop a, 0.147) | desk (Table b, 0.125) | keyboard (Laptop a, 0.122) |
| 1 | a coffee machine | name | 1 | toaster (Coffee Machine a, 0.125) | oven (Kitchen a, 0.078) | counter (Kitchen a, 0.074) |
| 1 | a wall clock | name | 1 | clock (Wall Clock a, 0.152) | clock (Digital Clock a, 0.106) | cabinet (part of the building, 0.096) |
| 1 | a television | name | 1 | tv (TV a, 0.137) | shelf (part of the building, 0.126) | remote (Remote a, 0.116) |
| 1 | a remote control | name | 1 | remote (Remote a, 0.156) | coffee table (Coffee table a, 0.098) | book (Stack of Books f, 0.095) |
| 1 | a black office chair | description | 1 | office chair (Office Chair base a, 0.127) | chair (Chair b, 0.108) | lamp (Bed lamp b, 0.101) |
| 1 | a white coffee cup | description | 1 | bowl (Cup c, 0.127) | bowl (Cup a, 0.110) | table (Table a, 0.096) |
| 1 | an orange cushion | description | 1 | pillow (Sofa a, 0.169) | pillow (Sofa a, 0.137) | pillow (Sofa a, 0.105) |
| 1 | a small green plant | description | 1 | potted plant (Plant a, 0.119) | vase (Plant a, 0.113) | vase (Plant a, 0.110) |
| 1 | a round wooden table | description | 1 | table (Table a, 0.142) | stool (several objects in one mask, 0.119) | stool (several objects in one mask, 0.110) |
| 1 | something to read | use | 1 | book (Journal c, 0.109) | book (Journal c, 0.104) | book (Journal a, 0.099) |
| 1 | something to sit on | use | 1 | chair (Chair b, 0.116) | office chair (Office Chair base a, 0.113) | stool (several objects in one mask, 0.104) |
| 1 | something to make coffee with | use | 1 | toaster (Coffee Machine a, 0.107) | bowl (Cup c, 0.097) | table (Table a, 0.096) |
| 1 | a place to sleep | use | 1 | bed (Bed b, 0.117) | end table (Bed table b, 0.111) | pillow (Bed b, 0.101) |
| 1 | something that tells the time | use | 1 | clock (Wall Clock a, 0.135) | clock (Digital Clock a, 0.108) | picture (Picture f, 0.090) |
| 1 | a dog | absent | no such object | office chair (Office Chair base a, 0.061) | sink (Kitchen a, 0.059) | lamp (Ceiling lamp j, 0.059) |
| 2 | a light switch | name | object is not in the map | toaster (Coffee Machine a, 0.098) | book (Stack of Books f, 0.092) | picture (Picture d, 0.090) |
| 2 | a dinner plate | name | object is not in the map | lamp (Ceiling lamp b, 0.084) | bowl (Cup c, 0.083) | table (Table a, 0.082) |
| 2 | a drinking glass | name | object is not in the map | lamp (Ceiling lamp b, 0.081) | bowl (Cup a, 0.080) | vase (Plant a, 0.080) |
| 2 | pink fruit on a plate | description | object is not in the map | table (Table a, 0.077) | book (Journal c, 0.036) | lamp (Ceiling lamp b, 0.031) |
| 2 | a picture with coloured triangles | description | 1 | picture (Picture e, 0.168) | book (Journal c, 0.089) | picture (Picture f, 0.086) |
| 2 | a black and white portrait of a woman | description | 1 | picture (Picture b, 0.146) | pillow (Sofa a, 0.077) | pillow (Bed b, 0.068) |
| 2 | a photo of city traffic at night | description | 1 | picture (Picture a, 0.128) | book (Stack of Books f, 0.057) | picture (Picture f, 0.050) |
| 2 | something to heat food | use | 2 | book (Stack of Books f, 0.080) | oven (Kitchen a, 0.080) | counter (Kitchen a, 0.079) |
| 2 | a bicycle | absent | no such object | lamp (Bed lamp b, 0.095) | lamp (Ceiling lamp k, 0.062) | lamp (Ceiling lamp j, 0.060) |

Batch 1: correct object first in 17 of 17, in the top 5 in 17 of 17. The object was missing from the map in 0.  
Batch 2: correct object first in 3 of 8, in the top 5 in 4 of 8. The object was missing from the map in 4.
<!-- /queries-table -->

- The first batch was written by someone who knew what the apartment contains, and all of its objects were mapped. It shows what works, not a success rate.
- The second batch shows the limit: **search only finds what the detector found.** The light switches, plates, glasses and fruit were never mapped, so no query can find them.
- Search does not depend on the detector's word. The coffee machine was labelled "toaster" and is still found, because the query is compared with the picture of the object.
- "An orange cushion" was checked by eye: the first result is the orange one.

## Live with vS-Graphs on a real recording

TUM `fr3/long_office_household` at normal speed, with vS-Graphs and the object mapper running together:

<!-- live-table -->
| Measure | Value |
|---|---|
| Playback speed | 1.0 x |
| Keyframes mapped | 289 |
| Keyframes dropped | 0 |
| Longest queue of waiting keyframes | 41 |
| Time per keyframe | 0.27 s, of which perception 0.17 s |
| Map objects | 68 |
| Keyframe error of vS-Graphs (RMSE, full alignment) | 1.2 cm, 0.65 degrees |
| Keyframes removed by vS-Graphs after mapping | 3 |
| Object shift caused by pose corrections | 0.6 cm median, 3.3 cm largest |
| Object position error with the first poses | 1.8 cm median, 7.3 cm largest |
| Object position error after following the corrections | 1.4 cm median, 5.8 cm largest |
<!-- /live-table -->

The object error compares the object positions with the ones that the true camera path gives. Objects follow the corrections of vS-Graphs, including those attached to keyframes that vS-Graphs removed later.

The flat dataset was also run live through the node, with true poses. The live run gave the same keyframes, masks and descriptors as the offline script, and the same change list.

## Reproduce

```bash
D=~/ov_objects_data   # flat/ and tum/ inside, see the README
scripts/process_visit.py $D/flat/bags/run1 $D/runs/visit1_yoloe --source yoloe --object-ids $D/flat/bags/object_ids.json --true-poses
scripts/process_visit.py $D/flat/bags/run2 $D/runs/visit2_yoloe --source yoloe --object-ids $D/flat/bags/object_ids.json --true-poses
scripts/process_visit.py $D/flat/bags/run1 $D/runs/visit1_truth --source truth --object-ids $D/flat/bags/object_ids.json --true-poses
scripts/process_visit.py $D/flat/bags/run2 $D/runs/visit2_truth --source truth --object-ids $D/flat/bags/object_ids.json --true-poses
scripts/make_truth.py $D
scripts/evaluate.py $D --noise   # every table and figure of this page
```

## Limits

- One simulated apartment, one pair of visits, eight moved objects.
- True camera poses, and visits aligned by their true starting poses.
- The vocabulary has 60 words, chosen by a fixed rule: the indoor classes of COCO, then ScanNet200 in order, without structure. The dataset's label list was seen by accident before the list was made. The rule was used so that this could not influence it.
- The office chair, the laptop and other new objects were judged only on places seen in both visits.
- Repeating the evaluation gives the same numbers, because poses and masks are saved. vS-Graphs itself is not deterministic.
