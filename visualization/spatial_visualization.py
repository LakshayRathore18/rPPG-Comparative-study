"""Render representative frames from lossless decoded and spatial caches."""
import cv2
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from pipeline.spatial_cache import BLOCK, names
from pipeline.stage_03_superpixel_segmentation import boundary_overlay
from visualization.comparison_visualization import save
from pipeline.storage import atomic

GROUP_COLORS = np.array(plt.get_cmap("tab10").colors[:8])
MISSING_COLOR = np.array([.32, .32, .32])


def image(path, rgb):
    encoded, png = cv2.imencode(".png", np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.uint8))
    if not encoded:
        raise ValueError(f"PNG encoding failed for {path}")
    atomic(path, lambda stream: stream.write(png.tobytes()))


def group_masks(path, groups, title):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    fig.suptitle(title)
    for group, ax in enumerate(axes.flat):
        masked = np.broadcast_to((.92, .93, .94), (*groups.shape, 3)).copy()
        masked[groups == group] = GROUP_COLORS[group]
        masked[groups < 0] = MISSING_COLOR
        ax.imshow(masked, interpolation="nearest")
        ax.set_title(f"Group {group}", color=GROUP_COLORS[group], fontsize=11, fontweight="bold")
        ax.set_axis_off()
    fig.supxlabel("Pale grey marks other groups. Dark grey marks unassigned pixels.")
    return save(fig, path)


def _index(array, offsets, index):
    return array[offsets[index]:offsets[index + 1]]


def render_frame(output, paths, load_array, verify_file, recording, spatial, index):
    """Read only one frame and its matching snapshots. Callers supply cache locations."""
    first = index // BLOCK * BLOCK
    offset = index - first
    pixel_path, _, _ = names(paths["01"], first)
    pixels = np.load(verify_file(pixel_path), mmap_mode="r", allow_pickle=False)
    try:
        frame = pixels[offset].copy()
    finally:
        pixels._mmap.close()
    tag = f"frame_{index:06d}"
    image(output/"stage_01_decoded_frames"/f"{tag}.png", frame[:, :, ::-1])
    rendered = ["01"]
    if spatial == "face_roi" and "02" in paths:
        _, face_path, _ = names(paths["02"], first)
        face = load_array(face_path)
        drawn = frame.copy()
        for x, y, width, height in _index(face["raw_xywh"], face["detection_offsets"], offset):
            cv2.rectangle(drawn, (x, y), (x + width - 1, y + height - 1), (230, 173, 0), 2)
        x, y, right, bottom = face["crop_xyxy"][offset]
        if face["roi_valid"][offset]:
            cv2.rectangle(drawn, (x, y), (right - 1, bottom - 1), (0, 220, 255), 2)
        cv2.putText(drawn, str(face["status"][offset]), (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 255), 2)
        image(output/"stage_02_face_detection"/f"{tag}_boxes.png", drawn[:, :, ::-1])
        if not face["roi_valid"][offset]:
            return rendered
        frame = frame[y:bottom, x:right]
        image(output/"stage_02_face_detection"/f"{tag}_crop.png", frame[:, :, ::-1])
        rendered.append("02")
    if "03" not in paths:
        return rendered
    _, label_file, _ = names(paths["03"], first)
    block = load_array(label_file)
    if spatial == "face_roi":
        labels = _index(block["labels"], block["label_offsets"], offset).reshape(block["label_shapes"][offset])
        means = _index(block["mean_rgb"], block["region_offsets"], offset)
    else:
        labels = block["labels"][offset]
        means = None
        if "04" in paths:
            _, features_file, _ = names(paths["04"], first)
            means = _index(load_array(features_file)["mean_rgb"], block["offsets"], offset)
    image(output/"stage_03_superpixels"/f"{tag}.png", boundary_overlay(frame, labels)[:, :, ::-1])
    rendered.append("03")
    if means is not None:
        image(output/"stage_04_mean_colours"/f"{tag}.png", np.rint(means[labels]).clip(0, 255))
        rendered.append("04")
    if "05" in paths:
        grouping = load_array(paths["05"]/"grouping.npz")
        groups = _index(grouping["dominant_group"], grouping["frame_region_offsets"], index)
        palette = np.vstack((MISSING_COLOR, GROUP_COLORS))
        fig, ax = plt.subplots(figsize=(8.4, 6), layout="constrained")
        labels_by_group = groups[labels]
        title = f"{recording}  |  {spatial.replace('_', ' ')}  |  frame {index}"
        ax.imshow(palette[labels_by_group + 1], interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
        handles = [Patch(color=color, label=f"Group {i}") for i, color in enumerate(GROUP_COLORS)]
        handles.append(Patch(color=MISSING_COLOR, label="Unassigned"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.015), ncols=5, fontsize=8)
        save(fig, output/"stage_05_colour_groups"/f"{tag}.png")
        group_masks(output/"stage_05_colour_groups"/f"{tag}_group_masks.png", labels_by_group, title)
        rendered.append("05")
    return rendered


def representative_indices(count, valid=None):
    targets = np.array([0, count // 2, count - 1])
    if valid is None:
        return list(map(int, targets))
    eligible = np.flatnonzero(valid)
    if not len(eligible):
        return []
    return list(dict.fromkeys(int(eligible[np.argmin(abs(eligible - target))]) for target in targets))
