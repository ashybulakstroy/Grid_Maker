"""Printed ordinals audit the mesh; missing boundaries require real ink."""
import html
import json
import re
from time import perf_counter

import cv2
import numpy as np


def classify_sequence(observations, threshold=.85):
    matches, mismatches, unknown = [], [], []
    for row, result in observations.items():
        raw = str((result or {}).get('text', '')).strip()
        confidence = float((result or {}).get('confidence') or 0)
        value = int(raw.rstrip('.)')) if re.fullmatch(r'\d{1,4}[.)]?', raw) else None
        item = {'row': int(row), 'raw': raw, 'value': value, 'confidence': confidence,
                'model_id': (result or {}).get('model_id'), 'wall_ms': (result or {}).get('wall_ms')}
        if value is None or confidence < threshold:
            unknown.append(item)
        elif value == int(row):
            matches.append(item)
        else:
            item['offset'] = value-int(row)
            mismatches.append(item)
    positive = [x for x in mismatches if x['offset'] > 0]
    repeated = any(a['offset'] == b['offset'] and 0 < b['row']-a['row'] <= 2
                   for a, b in zip(positive, positive[1:]))
    return {'status': 'mismatch' if mismatches else 'consistent' if matches else 'unverified',
            'matches': matches, 'mismatches': mismatches, 'unknown': unknown,
            'consistent_shift': repeated,
            'missing_hint': max((x['offset'] for x in positive), default=0)}


def inspect_ordinals(rect, number_col, crop, read):
    t0 = perf_counter()
    observations, crops = {}, {}
    if number_col is None:
        return {'status': 'unverified', 'observations': {}, 'reason': 'no_number_column'}, crops
    for row in range(1, len(rect.ys)-1):
        cell, _, bbox = crop(rect, row, number_col)
        started = perf_counter()
        result = dict(read(cell, row) or {})
        result.setdefault('wall_ms', round((perf_counter()-started)*1000, 3))
        result['source_bbox'] = bbox
        observations[row] = result
        crops[row] = cell
    report = classify_sequence(observations)
    report.update(observations=observations, elapsed_ms=round((perf_counter()-t0)*1000, 3))
    return report, crops


def confirm_repaired_sequence(before, after):
    """Every reliable shifted witness must reappear at its printed position."""
    verified = {item['row'] for item in after.get('matches', [])}
    witnesses = {item['value'] for item in before.get('mismatches', []) if item['offset'] > 0}
    if (after.get('status') != 'consistent' or len(verified) < 2 or 1 not in verified
            or not witnesses or not witnesses.issubset(verified)):
        raise ValueError('ordinal_recovery_sequence_not_confirmed')


def same_separator(first, second, probe):
    """Two paths sharing ends and most of their span are not two rows."""
    delta = np.abs(first.eval(probe)-second.eval(probe))
    return (float(np.median(delta)) < 2 and float((delta < 3).mean()) >= .75
            and max(float(delta[0]), float(delta[-1])) < 3)


def recover_missing_boundaries(image, rect, report):
    """Scan the affected physical bands; trace only independently visible rules."""
    from .recovered_rule_trace import trace_boundary
    from .trace_printed_rules_v16 import MeasuredPolylineRule
    graph = rect.info.get('source_grid')
    mapping = rect.info.get('cell_mesh') if rect.method == 'original_cells' else rect
    missing = report.get('missing_hint', 0)
    if graph is None or mapping is None or not 1 <= missing <= 4:
        raise ValueError('ordinal_recovery_no_bounded_missing_row_hint')
    if len(mapping.xs) != len(graph['vertical']) or len(mapping.ys) != len(graph['horizontal']):
        raise ValueError('ordinal_recovery_mapping_mismatch')
    xs, ys = list(map(round, mapping.xs)), list(map(round, mapping.ys))
    # A positive jump localizes the lost separator between the last matched
    # ordinal and this band. Include the header when the first item is missing.
    # Avoid repeatedly scanning the same unverified tail after an early jump.
    # Search only up to the first reliable witness for each observed offset.
    bands = set()
    for offset in sorted({x['offset'] for x in report['mismatches'] if x['offset'] > 0}):
        witness = next(x for x in report['mismatches'] if x['offset'] == offset)
        earlier = [x['row'] for x in report['matches'] if x['row'] < witness['row']]
        earlier += [x['row'] for x in report['mismatches']
                    if 0 < x['offset'] < offset and x['row'] < witness['row']]
        # The witness itself can be a merged band whose OCR kept only its
        # second number. Inspect it as well as the bands before the jump.
        bands.update(range(max([0]+earlier), min(witness['row']+1, len(ys)-1)))
    candidates, records, band_records = [], [], []
    for band in sorted(bands):
        x0, x1 = xs[0], xs[-1]
        y0, y1 = ys[band], ys[band+1]
        if y1-y0 < 28:
            continue
        # Include a margin for morphological kernels and reference borders.
        xa, xb = max(0, x0-5), min(mapping.map_x.shape[1], x1+6)
        ya, yb = max(0, y0-5), min(mapping.map_x.shape[0], y1+6)
        patch = cv2.remap(image, mapping.map_x[ya:yb, xa:xb].astype('f'),
                          mapping.map_y[ya:yb, xa:xb].astype('f'), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 1), np.uint8))
        ridge = cv2.morphologyEx(bh, cv2.MORPH_OPEN, np.ones((1, max(7, min(11, round(.015*(x1-x0))))), np.uint8))
        ridge = ridge[:, x0-xa:x1-xa+1]
        cov = (ridge >= 3).mean(axis=1)
        top, bottom = y0-ya, y1-ya
        # Outer table borders are often darker/thicker than internal rules.
        # Compare a missing internal separator with existing internal borders.
        reference_levels = ([top] if band > 0 else []) + ([bottom] if band+1 < len(ys)-1 else [])
        if not reference_levels:
            continue
        borders = [ridge[max(0, y-3):min(len(ridge), y+4)].max(axis=0).astype(float)
                   for y in reference_levels]
        reference_coverage = float(np.median([(v >= 3).mean() for v in borders]))
        reference_contrast = float(np.median([np.median(v) for v in borders]))
        margin = max(9, round(.12*(y1-y0)))
        trace_radius = max(5, min(12, round(.12*(y1-y0))))
        # A real slanted/bent separator need not occupy one raster row.
        # This broad screen proposes seeds only; the final narrow continuous
        # path must still satisfy the original optical and column thresholds.
        corridor_coverage = (cv2.dilate(ridge, np.ones((2*trace_radius+1, 1), np.uint8)) >= 3).mean(axis=1)
        seed_score = corridor_coverage + .02*cov
        seeds = []
        for y in range(top+margin, bottom-margin):
            if (corridor_coverage[y] >= max(.75, .8*reference_coverage)
                    and seed_score[y] == max(seed_score[max(0, y-4):y+5])):
                if not seeds or y-seeds[-1] > 7:
                    seeds.append(y)
                elif seed_score[y] > seed_score[seeds[-1]]:
                    seeds[-1] = y
        band_records.append({'band': band, 'height': y1-y0, 'trace_radius': trace_radius,
                             'max_single_row_coverage': float(cov[top+margin:bottom-margin].max(initial=0)),
                             'max_corridor_coverage': float(corridor_coverage[top+margin:bottom-margin].max(initial=0)),
                             'seeds': seeds})
        for seed in seeds:
            try:
                pts, proof = trace_boundary(ridge, seed, radius=trace_radius)
                yy = np.rint(pts[:, 1]).astype(int)
                support = ridge[yy, np.arange(len(pts))] >= 3
                contrast = float(np.median(ridge[yy, np.arange(len(pts))]))
                # Internal header separators may be printed much paler than
                # their neighbours. Relative quality here measures continuous
                # supported length; contrast retains an absolute ink floor.
                # Full-column support and every shifted OCR witness remain
                # mandatory before this proposal can replace the mesh.
                if support.mean() < .80*reference_coverage or contrast < 3:
                    raise ValueError('ordinal_separator_below_relative_quality:' + str({
                        'coverage': float(support.mean()), 'reference_coverage': reference_coverage,
                        'contrast': contrast, 'reference_contrast': reference_contrast}))
                per_column = [float(support[a-x0:b-x0].mean()) for a, b in zip(xs[:-1], xs[1:])]
                if min(per_column) < .65:
                    raise ValueError('ordinal_separator_not_supported_in_every_column')
                px = (pts[:, 0]+x0).astype('f')[None]
                py = (pts[:, 1]+ya).astype('f')[None]
                sx = cv2.remap(mapping.map_x, px, py, cv2.INTER_LINEAR)[0]
                sy = cv2.remap(mapping.map_y, px, py, cv2.INTER_LINEAR)[0]
                source = np.column_stack((sx, sy))
                rule = MeasuredPolylineRule(source, image.shape)
                probe = (source[:, 0]-image.shape[1]/2)/image.shape[1]
                if (np.min(rule.eval(probe)-graph['horizontal'][band].eval(probe)) < 6 or
                        np.min(graph['horizontal'][band+1].eval(probe)-rule.eval(probe)) < 6):
                    raise ValueError('ordinal_separator_crosses_existing_rule')
                # A second seed may follow the same physical separator and
                # briefly wander into nearby glyphs. Shared endpoints and a
                # shared majority of its span cannot define a second row.
                if any(same_separator(rule, other, probe) for other in candidates):
                    records.append({'band': band, 'status': 'duplicate', 'seed': seed})
                    continue
                candidates.append(rule)
                records.append({'band': band, 'status': 'candidate', 'reference_coverage': reference_coverage,
                                'reference_contrast': reference_contrast, 'contrast': contrast,
                                'column_coverage': per_column, **proof,
                                'source_points': source[::max(1, len(source)//80)].round(3).tolist()})
            except ValueError as exc:
                records.append({'band': band, 'status': 'rejected', 'reason': str(exc)})
    if len(candidates) != missing:
        raise ValueError('ordinal_recovery_boundary_count:' + str({'expected': missing, 'found': len(candidates),
                                                                 'scans': records, 'bands': band_records}))
    horizontal = sorted(list(graph['horizontal'])+candidates, key=lambda r: r.position)
    return {**graph, 'horizontal': horizontal}, {'added_rows': len(candidates), 'preserved_horizontal': len(graph['horizontal']),
                                                'method': 'printed_ordinal_guided_pixel_separators', 'boundaries': records,
                                                'scanned_bands': band_records}


def save_ordinal_debug(job_dir, report, crops, *, label='initial'):
    directory = job_dir/'problem_grid_numbers'
    directory.mkdir(exist_ok=True)
    (directory/f'{label}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for row, result in report['observations'].items():
        name = f'{label}_{row:03d}.png'
        (directory/name).write_bytes(cv2.imencode('.png', crops[row])[1].tobytes())
        rows.append('<tr><td>'+str(row)+'</td><td>'+html.escape(str(result.get('text', '')))+
                    '</td><td>'+html.escape(str(result.get('confidence')))+
                    '</td><td>'+html.escape(str(result.get('model_id')))+
                    '</td><td>'+html.escape(str(result.get('wall_ms')))+
                    '</td><td><img style="max-height:160px" src="'+name+'"></td></tr>')
    (directory/f'{label}.html').write_text('<!doctype html><meta charset="utf-8"><title>Печатные номера строк</title>'
        '<h1>Печатные номера строк: '+label+'</h1><p>Номер сетки сравнивается с реальным OCR, а не с производной нумерацией.</p>'
        '<table border="1"><tr><th>Номер сетки</th><th>OCR</th><th>Уверенность</th><th>Модель</th><th>Время, мс</th><th>Фото</th></tr>'+
        ''.join(rows)+'</table>', encoding='utf-8')
