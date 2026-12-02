# L10: Box IoU and non-maximum suppression, vectorised

Timed live-coding format (30 min, AI off). Perception basics that come up when a robot team uses an object
detector in front of the policy (grasp candidates, object tracking, success detection from boxes).

Do: `box_iou(a, b)` for boxes in (x1, y1, x2, y2), shapes (N, 4) and (M, 4) → (N, M), fully vectorised (no Python loop
over boxes); `nms(boxes, scores, iou_threshold)` → indices kept, highest score first.
Run: `uv run pytest labs/c_perception_vla/L10_iou_nms`.

**Stuck? read this.** Intersection corners: top-left = max of the top-lefts, bottom-right = min of the bottom-rights,
broadcast (N, 1, 2) against (1, M, 2); clamp widths/heights at 0. IoU = inter / (area_a + area_b − inter). NMS: sort by
score, keep the best, drop every remaining box with IoU > threshold against it, repeat.

**Follow-ups (out loud, then check):**
1. Complexity of NMS, and how detectors make it fast on GPU.
2. Why does NMS hurt in crowded scenes, and what replaces it?
3. IoU = 0 for two boxes that do not overlap, whatever their distance: why is that a problem as a loss, and the fix?

<details><summary>Answers</summary>

1. O(N²) in the worst case (pairwise IoU); batched IoU matrix on GPU, per-class or batched NMS (offset boxes by class),
   top-k pre-filtering.
2. Overlapping true objects suppress each other; Soft-NMS (decay scores instead of deleting), or set-based detectors (DETR)
   with no NMS at all.
3. No gradient when boxes do not overlap; GIoU/DIoU add a term for the enclosing box or centre distance.
</details>
