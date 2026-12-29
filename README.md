# open_vocab_objects_ros

An object layer for [vS-Graphs](https://github.com/snt-arg/visual_sgraphs) that maps objects on two visits to the same place, reports what moved, what is new and what is gone, and finds objects by free text.

![Changes between two visits, as reported by the program](docs/media/changes.gif)

*Real program output on a simulated apartment (data: Schmid et al.). Every reported change is drawn, wrong ones in grey.*

## What it does

- **Maps objects live** on top of vS-Graphs. It detects objects in every keyframe with YOLOE, lifts them to 3D and describes each with SigLIP 2.
- **Follows pose corrections.** Objects are attached to keyframes, so they move when vS-Graphs corrects its map or removes keyframes.
- **Compares two visits** and sorts objects into *unchanged*, *moved*, *new*, *gone* and *not re-observed*. An object is only called gone when its old place was seen again and found empty.
- **Searches by text**, for example "something to read" or "an orange cushion".

The project asks one question: **does open-vocabulary appearance recognise moved objects better than geometry alone, or geometry plus class labels?**

## Results

One simulated apartment, two visits, true camera poses. Thresholds were fixed on visit 1 before visit 2 was processed.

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

**In short:** with detected (YOLOE) masks, appearance found 6 of 8 moved objects again, labels 4 and geometry 3. Appearance did not avoid mistakes: it made as many wrong pairs as labels. Identical objects, such as the two chairs, are told apart only by their distance.

Live with vS-Graphs on a real recording (TUM), the mapper kept up at normal speed and dropped no keyframe.

[docs/RESULTS.md](docs/RESULTS.md) has every changed object, the cause of every type of error, the effect of pose drift and all search results.

## How it works

```mermaid
flowchart LR
  cam[RGB-D camera] --> vsg[vS-Graphs]
  cam --> map
  vsg -- keyframe list --> map[object_mapper]
  map --> live[markers, object list, text search]
  map -- saved visit --> cmp[visit comparison]
  prev[saved earlier visit] --> cmp
  cmp --> out[unchanged, moved, new, gone, not re-observed]
```

For every new keyframe the mapper detects objects from a [60-word vocabulary](config/vocabulary.yaml), cuts them out of the depth image, computes a descriptor and assigns them one to one to the mapped objects. The three matchers differ only in the evidence they use: 3D overlap, 3D overlap and label, or 3D overlap and appearance. [docs/DESIGN.md](docs/DESIGN.md) explains the decisions.

## How it connects to vS-Graphs

It reads `/vs_graphs/keyframe_list` and the camera topics, and sends nothing back. vS-Graphs is used unchanged, and this package does not improve its localisation.

| Interface | Name |
|---|---|
| Topics | `/ov_objects/objects`, `markers`, `changes`, `query_result`, `scene`, `detections_image` |
| Services | `/ov_objects/query` (text search), `/ov_objects/save_map` |

## Install

You need a working vS-Graphs workspace on ROS 2 Jazzy, with PyTorch and transformers, and an NVIDIA GPU. [docs/INTEGRATION.md](docs/INTEGRATION.md) shows how to add this package to the vS-Graphs Docker image.

```bash
cd ~/workspace/src
git clone https://github.com/toghrulkazimov/open_vocab_objects_ros.git
python3 -m pip install "numpy<2" -r open_vocab_objects_ros/requirements.txt
open_vocab_objects_ros/scripts/download_models.sh
cd .. && colcon build --symlink-install --packages-select open_vocab_objects_ros && source install/setup.bash
```

## Run

vS-Graphs and the object layer together, here with the topics and camera file of the TUM recording:

```bash
ros2 launch open_vocab_objects_ros vsgraphs_with_objects.launch.py sensor_config:=TUM3 camera_frame:=kinect launch_rviz:=true
ros2 bag play fr3_office --clock 100
```

Search, save the visit, and compare a later visit with it:

```bash
ros2 run open_vocab_objects_ros find_object.py "something to read"
ros2 service call /ov_objects/save_map open_vocab_objects_ros/srv/SaveObjectMap "{folder: '/path/visit1'}"
ros2 launch open_vocab_objects_ros objects.launch.py previous_map:=/path/visit1
```

To compare visits, both maps must share one frame. The mapper aligns each visit with one known camera pose at its start (`reference_pose_topic`).

## Reproduce the results

Download the data into one folder. The apartment dataset is for non-commercial use and is not included here.

```bash
D=~/ov_objects_data && mkdir -p $D/flat/raw $D/tum
curl -L -o $D/flat/raw/flat_dataset.zip https://www.research-collection.ethz.ch/bitstreams/06293023-dd76-43c6-9cd6-3a0fc3053afb/download
unzip -q $D/flat/raw/flat_dataset.zip -d $D/flat/raw
TUM=https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household
curl -L --output-dir $D/tum -O $TUM.bag -O $TUM-groundtruth.txt
rosbags-convert --src $D/tum/rgbd_dataset_freiburg3_long_office_household.bag --dst $D/tum/fr3_office --dst-typestore ros2_jazzy \
  --include-topic /camera/rgb/image_color /camera/rgb/camera_info /camera/depth/image
scripts/convert_flat.py $D/flat/raw/flat_dataset $D/flat/bags
```

Then follow the commands at the end of [docs/RESULTS.md](docs/RESULTS.md#reproduce). `scripts/evaluate.py` regenerates every table and figure in about two minutes, and `scripts/make_video.sh` renders the video. The tests need no ROS and no GPU: `python3 -m pytest test`.

## Limitations

- **Small evidence.** One simulated apartment, two visits, eight moved objects.
- **True poses replaced SLAM for the two-visit comparison.** vS-Graphs could not track that dataset, because its frames turn by up to 47 degrees. The visits are also aligned with true starting poses.
- **Sensitive to pose errors.** With 2 cm of added drift, 2 to 9 unchanged objects are reported as changed.
- **Identical objects cannot be told apart by appearance.** The nearest one wins.
- **A replaced object can look moved.** A dark bed swapped for a white one was reported as the same bed.
- **Search only finds what the detector picked up.** Light switches, plates and glasses were never mapped.
- **The object layer only reads from vS-Graphs** and does not improve its localisation.

## Related work

This project claims no new method. It combines ideas from:

- [ConceptGraphs](https://arxiv.org/abs/2309.16650) and [DualMap](https://arxiv.org/abs/2506.01950): geometric and semantic similarity together
- [OVO](https://arxiv.org/abs/2411.15043): updating an object map after loop closure
- Khronos (RSS 2024) and [Panoptic Multi-TSDFs](https://arxiv.org/abs/2109.10165): reasoning about change
- [YOLOE](https://arxiv.org/abs/2503.07465) for detection and SigLIP 2 for descriptors
- [vS-Graphs](https://doi.org/10.1109/LRA.2026.3703649), the system it extends

## Credits and licence

- Apartment data: Schmid et al., *Panoptic Multi-TSDFs*, ICRA 2022, [DOI 10.3929/ethz-c-000788335](https://doi.org/10.3929/ethz-c-000788335). In copyright, non-commercial use permitted.
- Real recording: [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) `fr3/long_office_household`, CC BY 4.0.
- Code: [AGPL-3.0](LICENSE), because it uses Ultralytics, which is AGPL-3.0.
