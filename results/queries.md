<!-- Written by scripts/run_queries.py. Do not edit. -->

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
