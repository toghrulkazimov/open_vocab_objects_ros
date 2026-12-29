# Design notes

Decisions that are not obvious from the code, and why they were made.

## Input

- **Only `keyframe_list` is read from vS-Graphs.** Its stamps are the capture times of the images, so each keyframe is matched to its RGB image within 1 ms and to the nearest depth image within 20 ms.
- **Callbacks only store messages.** One worker thread does the slow work. Images of a waiting keyframe are kept until it is processed, so a slow GPU causes a delay and not a gap. A keyframe whose images never arrived is logged as an error and counted.
- **A restarted list marks the run as invalid.** vS-Graphs starts a new map when it loses track, and the old coordinates mean nothing then.

## Objects

- **Points are stored in the camera frame of their keyframe.** World positions come from the latest keyframe list. When vS-Graphs removes a keyframe, its observations are attached to the nearest surviving one with the last known relative pose.
- **Overlap is measured in both directions and only where both sides could be seen.** Otherwise a table seen from the left and from the right would be two tables.
- **A descriptor is the mean of the five largest views.** Small and cut-off views blur it.
- **An object needs 3 keyframes to be shown, and 5 before a change is reported for it.** Most false reports on visit 1 came from scraps seen three or four times.

## Comparing visits

1. *Unchanged*: same place by overlap, and compatible under the matcher in use.
2. *Moved*: one-to-one assignment of the leftovers. A small penalty for distance decides between equal candidates.
3. *Gone* and *new* need evidence of absence. The points of the object are projected into the depth images of the other visit. Only depth clearly behind a point shows that the place was empty. Depth in front of it means the view was blocked.
4. Everything else is *not re-observed*, with the reason.

## Choosing thresholds

Visit 1 and TUM only, before visit 2 was processed:

| Setting | Value | How it was chosen |
|---|---|---|
| Image size for YOLOE | 960 | Framed pictures were found from this size on, with fewer duplicates than at 640 (visit 1) |
| `moved_similarity` | 0.90 | Simulated moves of visit 1 objects, each described from its left and its right views (`tune_moves.py`): best or close to best number of correct minus wrong pairs with both mask sources |
| `moved_label` | 0.50 | The same simulation |
| `same_place` | 0.60 | Objects of visit 1 shifted by known distances (`tune_place.py`): with true masks, unshifted objects keep their place, and at 10 cm three quarters no longer do |
| `min_views` for changes | 5 | False changes between two halves of visit 1 and of TUM |

The label and the appearance matcher were tuned with the same procedure.

## Things that did not work

- **vS-Graphs on the apartment dataset.** Its frames are too far apart (up to 47 degrees). Three camera files, each on both visits, gave 11 to 16 separate maps per run. True poses are used instead and stated wherever it matters.
- **Labels alone for joining views.** Voted labels change between views, which split one object into several. All matchers therefore accept a clear 3D overlap without further evidence.
- **RViz for the video.** It renders in a virtual display, but the picture was too noisy to read from a distance. `video_scene.py` draws the same data instead.
