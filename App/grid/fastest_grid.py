"""FastestDet receipt boundaries followed by validated four-column geometry."""

from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import cv2
import onnxruntime as ort
from fast_receipt_grid import _candidate, _strokes, grid, pipeline


class FastestGrid:
    def __init__(self, path=None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(path or pipeline.ROOT / "models/fastest_grid.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def solve(self, image):
        return self.solve_with_prefetch(image, None)

    def solve_with_prefetch(self, image, prefetch, *, segmenter=None):
        h, w = image.shape[:2]
        small = cv2.resize(image, (160, 224), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        coords = self.session.run(["bounds"], {"image": x})[0]
        if (
            coords.shape != (4,)
            or not np.isfinite(coords).all()
            or np.any((coords < 0) | (coords > 1))
        ):
            return None, "invalid_bounds"
        return improved(image, coords * [w, h, w, h], prefetch=prefetch, segmenter=segmenter)


def rails(im, box, *, expanded=False):
    x, y, u, v = box
    width = u - x
    if width < 60 or not 0.18 < (v - y) / width < 4.6:
        return
    if not expanded and not 0.28 < (v - y) / width < 2.85:
        return
    pad = 0.15 * width
    l, t = max(0, int(x - pad)), max(0, int(y - pad))
    if expanded:
        t = 0
    crop = im[t : (None if expanded else int(v + pad)), l : int(u + pad)]
    scale = 560 / width
    gray = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
    )
    mask = cv2.morphologyEx(
        cv2.transpose(_strokes(cv2.transpose(ink))), cv2.MORPH_CLOSE, np.ones((17, 1), np.uint8)
    )
    lines = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a, b, w, h = cv2.boundingRect(c)
        if h < 0.48 * (v - y) * scale or w > 0.28 * h:
            continue
        lines.append(np.array([a, b, a + w, b + h]) / scale + [l, t, l, t])
    # Match the four-column layout, excluding nearby paper edges.
    from itertools import combinations

    if not 5 <= len(lines) <= 10:
        return
    best = 1e9
    for group in combinations(sorted(lines, key=lambda r: r[0]), 5):
        arr = np.array(group)
        mid = arr[:, [0, 2]].mean(1)
        span = mid[-1] - mid[0]
        if span < 0.68 * width:
            continue
        ratios = np.diff(mid) / span
        if min(ratios) < 0.045 or ratios[1] < 0.32:
            continue
        err = np.abs(ratios - [0.1, 0.49, 0.16, 0.25]).sum()
        err += np.abs(arr[:, [1, 3]] - np.median(arr[:, [1, 3]], axis=0)).sum() / width
        if err < best:
            best, lines = err, arr
    if best > 0.65:
        return
    top, bottom = np.median(lines[:, [1, 3]], axis=0)
    if top - t < 4 or t + crop.shape[0] - bottom < 4:
        return
    if lines[-1, 2] - lines[0, 0] < 0.68 * width:
        return
    return np.array([min(lines[:, 0]), top, max(lines[:, 2]), bottom])


def repair(im, e, fragmented):
    roi, edges = pipeline.area_for_table(im, dict(xyxy=e))
    x, y, u, v = roi
    if edges or (e[3] - e[1]) < 0.215 * (e[2] - e[0]):
        return
    if not 0.23 < (v - y) / (u - x) < 4.6:
        return
    crop = im[y:v, x:u]
    width = 440 if (v - y) < 0.45 * (u - x) else 600
    original = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(
        original,
        (width, round(width * (v - y) / (u - x))),
    )
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 17, 6
    )
    ink[:, : max(0, round((e[0] - x) * width / (u - x)) - 4)] = 0
    ink[:, round((e[2] - x) * width / (u - x)) + 4 :] = 0

    def stroke(a, n):
        a = cv2.dilate(a, np.ones((3, 1), np.uint8))
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
        return cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))

    vert = stroke(ink.T.copy(), 32).T
    hor = stroke(ink, 26)
    if fragmented:
        # Preserve thin sloping rules by testing local directions separately.
        src = cv2.dilate(ink, np.ones((3, 1), np.uint8))
        src = cv2.morphologyEx(src, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        for dy in (-4, -2, 2, 4):
            kernel = np.zeros((5, 31), np.uint8)
            cv2.line(kernel, (0, 2 - dy // 2), (30, 2 + dy // 2), 1)
            hor |= cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel)
    elif width == 440:
        hor = stroke(cv2.dilate(ink, np.ones((3, 1), np.uint8)), 36)
    hor[vert != 0] = 0
    shape = gray.shape
    vertical = grid.mask_rules(vert != 0, 1)
    horizontal = grid.mask_rules(hor != 0, 0)
    fit = grid.select_rules(horizontal, vertical, shape, set(edges))
    if not fit or len(fit[1]) != 5:
        return
    rows, rails, center, error = fit
    for rule in rows + rails:
        rule.source = rule.source.replace("unet_mask", "morphology")
    rows, rails = grid.refine(original, 0, shape, rows, rails)
    rows = grid.recover_rows(original, 0, shape, rows, rails)
    grid.refine_name_separator(original, shape, rows, rails)
    gaps = np.diff([r.at(center) for r in rows])
    # A tall item may contain wrapped text. Require extra evidence before
    # accepting a gap that might be two merged products.
    if len(gaps) > 4 and gaps.max() > 1.75 * np.median(gaps):
        if fragmented or gaps.max() > 2.4 * np.median(gaps):
            return
    result = pipeline.blank_result()
    result.update(roi=roi, route="geometry", receipt_length="unknown")
    pipeline._finalize_grid(result, rows, rails, shape, roi, 0, error, edges)
    if result["state"] != "candidate_supported":
        return
    if fragmented and result["min_row_support"] < 0.50:
        return
    pts = np.array(result["cells"]).reshape(-1, 2)
    limits = np.array([pts[:, 1].min(), pts[:, 1].max()])
    if max(abs(limits - e[[1, 3]])) > 0.55 * np.diff(limits)[0] / result["row_count"]:
        return
    result["total_row"] = pipeline.total_row(im, result)
    if result["total_row"]["state"] == "boxed_candidate":
        return result


def _direct_long_grid(image, bounds, segmenter):
    aspect = (bounds[3] - bounds[1]) / (bounds[2] - bounds[0])
    size = 384 if aspect < 2 else 448 if aspect < 2.4 else 576
    roi, edges = pipeline.area_for_table(image, dict(xyxy=bounds))
    result = pipeline.fit_grid_roi(image, segmenter, roi, edges, resolution=size)
    if result["state"] != "candidate_supported" or result.get("columns") != 4:
        return
    ys = np.asarray(result["cells"]).reshape(-1, 2)[:, 1]
    pitch = np.ptp(ys) / result["row_count"]
    if max(abs(ys.min() - bounds[1]), abs(ys.max() - bounds[3])) >= .55 * pitch:
        return
    result["total_row"] = pipeline.total_row(image, result)
    if result["total_row"]["state"] == "boxed_candidate":
        result.update(route="direct", receipt_length="unknown")
        return result


def improved(im, box, *, prefetch=None, segmenter=None):
    e = rails(im, box)
    if e is None:
        if prefetch and box[3]-box[1] > 2.3*(box[2]-box[0]):
            prefetch(paper=True)
        e = rails(im, box, expanded=True)
    if e is None:
        return None, "no_rails"
    audit = {"start": time.perf_counter()}
    tables = [dict(xyxy=e.tolist(), score=1.0)]
    roi, _ = pipeline.area_for_table(im, tables[0])
    l, t, r, b = roi
    w = e[2] - e[0]
    # Remove only the side margins beyond the confirmed outer rails.
    result = _candidate(
        im, tables, audit, rail_bounds=(e[0] - l - 0.012 * w, e[2] - l + 0.012 * w)
    )
    if result:
        pts = np.array(result["cells"]).reshape(-1, 2)
        limits = np.array([pts[:, 1].min(), pts[:, 1].max()])
        pitch = (limits[1] - limits[0]) / result["row_count"]
        if max(abs(limits - e[[1, 3]])) > 0.55 * pitch:
            return None, "end_rows"
    if not result:
        fragmented = audit["decision"] == "broken_rows"
        if fragmented and prefetch:
            prefetch()
        if fragmented and segmenter is not None and e[3] - e[1] > 1.75 * w:
            # Geometry uses only the read-only image, independent of the U-Net session.
            with ThreadPoolExecutor(max_workers=1) as pool:
                backup = pool.submit(repair, im, e, fragmented)
                direct = _direct_long_grid(im, e, segmenter)
                if direct is not None:
                    return direct, "direct_unet"
                result = backup.result()
        else:
            result = repair(im, e, fragmented)
        if result:
            return result, "repair"
    return result, audit["decision"]
