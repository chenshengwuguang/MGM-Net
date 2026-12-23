"""Table III: per-defect geometry on the intersection of matched references."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist

POINT, BLOB, LINE = 1, 2, 3  # shape_mask IDs, independent of semantic classes
ORDER = (POINT, LINE, BLOB)
HEADER = (
    "model", "point_diameter_px", "point_centroid_px", "point_area_px2",
    "line_width_px", "line_angle_deg", "line_area_px2",
    "blob_diameter_px", "blob_ASSD_px", "blob_area_px2",
)


def components(mask):
    return ndi.label(mask, structure=np.ones((3, 3), dtype=bool))


def match(ref, pred):
    """One class per image. Maximize match count first, then summed IoU."""
    r, n = ref
    p, m = pred
    if not n or not m:
        return {}
    pair = r.astype(np.int64) * (m + 1) + p
    hist = np.bincount(pair.ravel(), minlength=(n + 1) * (m + 1))
    hist = hist.reshape(n + 1, m + 1)
    joint = hist[1:, 1:]
    union = hist.sum(1)[1:, None] + hist.sum(0)[None, 1:] - joint
    scores = np.where(joint > 0, min(n, m) + 1 + joint / union, 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return {i + 1: j + 1 for i, j in zip(rows, cols) if joint[i, j] > 0}


def diameter(mask):
    # The contour follows the outside edges of unit pixel squares.
    points = np.argwhere(mask)
    corners = np.vstack([points + d for d in ((0, 0), (0, 1), (1, 0), (1, 1))])
    hull = corners[ConvexHull(corners).vertices]
    return pdist(hull).max()


def direction(mask):
    y, x = np.nonzero(mask)
    x, y = x - x.mean(), y - y.mean()
    u, v = x @ x - y @ y, 2 * (x @ y)
    if np.hypot(u, v) < 1e-12:
        raise ValueError("An elongated region has no unique principal axis.")
    return np.degrees(0.5 * np.arctan2(v, u))


def boundary(mask):
    # Four-neighbor erosion for boundary pixels, eight neighbors for objects.
    return np.argwhere(mask & ~ndi.binary_erosion(mask))


def errors(ref, pred, shape):
    area = abs(float(pred.sum()) - float(ref.sum()))
    if shape == LINE:
        def width(mask):
            return mask.sum() / mask.any(axis=0).sum()

        delta = abs((direction(pred) - direction(ref) + 90) % 180 - 90)
        return abs(width(pred) - width(ref)), delta, area
    size = abs(diameter(pred) - diameter(ref))
    if shape == POINT:
        offset = np.argwhere(pred).mean(0) - np.argwhere(ref).mean(0)
        return size, np.linalg.norm(offset), area
    a, b = boundary(ref), boundary(pred)
    assd = (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2
    return size, assd, area


def evaluate(samples, models):
    """Each sample is (unique image name, class map, morphology map, predictions)."""
    groups = {s: [] for s in ORDER}
    seen = set()
    if not models or len(set(models)) != len(models):
        raise ValueError("Supply distinct model names.")
    for name, gt, shapes, predictions in samples:
        if name in seen:
            raise ValueError(f"Duplicate image name: {name}")
        seen.add(name)
        if set(predictions) != set(models):
            raise ValueError(f"Missing or extra model predictions for {name}")
        if (gt.ndim != 2 or shapes.shape != gt.shape
                or not np.isin(shapes, [0, *ORDER]).all()
                or not np.array_equal(gt > 0, shapes > 0)):
            raise ValueError(f"Invalid reference or morphology map for {name}")
        for mask in [gt, *predictions.values()]:
            if mask.shape != gt.shape or not np.isin(mask, range(5)).all():
                raise ValueError(f"Expected aligned 2-D class IDs 0..4 for {name}")
        for cls in range(1, 5):
            reference = components(gt == cls)
            if not reference[1]:
                continue
            preds = [components(predictions[m] == cls) for m in models]
            matches = [match(reference, item) for item in preds]
            common = set.intersection(*(set(mm) for mm in matches))
            for i in sorted(common):
                ref = reference[0] == i
                labels = np.unique(shapes[ref])
                if len(labels) != 1:
                    raise ValueError(f"Mixed reference morphologies: {name}, class {cls}, ID {i}")
                shape = int(labels[0])
                groups[shape].append([
                    errors(ref, pred[0] == mapping[i], shape)
                    for pred, mapping in zip(preds, matches)
                ])
    if not seen:
        raise ValueError("Empty evaluation split.")
    counts = [len(groups[s]) for s in ORDER]
    averages = [
        np.mean(groups[s], axis=0) if groups[s] else np.full((len(models), 3), np.nan)
        for s in ORDER
    ]
    return np.hstack(averages), counts


def read_samples(dataset, paths):
    for sample in dataset:
        name = Path(sample["image_path"]).name
        predictions = {}
        for model, folder in paths.items():
            with Image.open(folder / (name + ".ids.png")) as im:
                predictions[model] = np.array(im)
        yield name, sample["mask"].numpy(), sample["shape_mask"].numpy(), predictions


def write_table(output, names, values):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for name, row in zip(names, values):
            writer.writerow([name] + [
                "" if np.isnan(value) else format(value, ".2f" if i % 3 == 2 else ".3f")
                for i, value in enumerate(row)
            ])


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mgs_net.data import make_dataset
    from mgs_net.runtime import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--pred", action="append", required=True, metavar="MODEL=DIR")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {}
    for item in args.pred:
        name, _, folder = item.partition("=")
        if not name or name in paths or not folder or not Path(folder).is_dir():
            parser.error(f"Expected a unique MODEL and existing directory: {item}")
        paths[name] = Path(folder)
    if args.output.exists():
        parser.error("Choose a new --output file.")
    dataset = make_dataset(load_config(args.config), args.split)
    values, counts = evaluate(read_samples(dataset, paths), list(paths))
    write_table(args.output, paths, values)
    print("Common matches (point, elongated, blob):", *counts)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
