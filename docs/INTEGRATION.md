# Adding the package to the vS-Graphs Docker image

The package is added like the others: cloned into `workspace/src` and built by the existing `colcon build` step. vS-Graphs itself is not changed.

## The edit

Add this block to the Jazzy Dockerfile **after** the YOSO checkpoint download and **before** the `rosdep install` step. In this place, all earlier layers stay cached, including the vS-Graphs clone.

```dockerfile
# ---- Open-vocabulary object layer (independent repository) ----
ARG OV_OBJECTS_REF=<full commit hash>
RUN git clone https://github.com/toghrulkazimov/open_vocab_objects_ros.git \
 && git -C open_vocab_objects_ros checkout "${OV_OBJECTS_REF}" \
 && python3 -m pip install --no-cache-dir "numpy<2" \
      -r open_vocab_objects_ros/requirements.txt
```

The `rosdep install` step must start with `apt-get update`, because the package lists were deleted by an earlier layer.

## Good to know

- **To pick up new code, change the commit hash.** Docker caches the clone, so a rebuild with the same hash keeps the old code.
- **`numpy<2` is required.** `cv_bridge` in ROS 2 Jazzy was built for numpy 1.
- **Ultralytics changes to 8.4.68.** YOLOE-26 needs 8.4 or later. The default YOSO segmenter of vS-Graphs does not use ultralytics.
- **Model weights are not in the image.** Run `scripts/download_models.sh` once in the container. They go to `~/.cache/ov_objects`.
- **RTX 50 cards:** the torchvision build in the image has no GPU kernel for non-maximum suppression on these cards. The package runs that one step on the CPU in its own process.

## Undo

Remove the block and rebuild. In a running container, delete `src/open_vocab_objects_ros` with its `build` and `install` folders, and reinstall the previous version with `python3 -m pip install "numpy<2" ultralytics==8.0.120`.

## Status

<!-- docker-status -->
The package was built and tested in the running vS-Graphs container. **A rebuild of the image with this edit has not been tested yet.**
<!-- /docker-status -->
