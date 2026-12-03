"""Wieloobiektowe wykrywanie ubrań przez wieloskalowe sliding window."""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from model import ClothingCNN

Detection = tuple[tuple[int, int, int, int], str, float]
EFFORT_SETTINGS = {
    1: ((0.30, 0.50, 0.75), 0.70, 1200),
    2: ((0.18, 0.28, 0.42, 0.60, 0.82), 0.50, 4000),
    3: ((0.12, 0.20, 0.30, 0.44, 0.60, 0.78, 0.95), 0.35, 12000),
}
EFFORT_ALIASES = {"fast": 1, "balanced": 2, "thorough": 3}
MERGE_GAP_RATIO = 0.05


def intersection_over_union(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _box_area(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _boxes_are_adjacent(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    gap_ratio: float,
) -> bool:
    first_width = first[2] - first[0]
    first_height = first[3] - first[1]
    second_width = second[2] - second[0]
    second_height = second[3] - second[1]
    if min(first_width, first_height, second_width, second_height) <= 0:
        return False
    if (
        max(first_width, second_width) > 2.5 * min(first_width, second_width)
        or max(first_height, second_height) > 2.5 * min(first_height, second_height)
    ):
        return False

    horizontal_gap = max(0, max(first[0], second[0]) - min(first[2], second[2]))
    vertical_gap = max(0, max(first[1], second[1]) - min(first[3], second[3]))
    horizontal_overlap = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    vertical_overlap = max(0, min(first[3], second[3]) - max(first[1], second[1]))

    side_by_side = (
        horizontal_gap <= gap_ratio * min(first_width, second_width)
        and vertical_overlap >= 0.5 * min(first_height, second_height)
    )
    stacked = (
        vertical_gap <= gap_ratio * min(first_height, second_height)
        and horizontal_overlap >= 0.5 * min(first_width, second_width)
    )
    diagonal = (
        horizontal_gap <= gap_ratio * min(first_width, second_width)
        and vertical_gap <= gap_ratio * min(first_height, second_height)
    )
    return side_by_side or stacked or diagonal


def _merge_adjacent_detections(detections: list[Detection]) -> list[Detection]:
    remaining = list(detections)
    merged: list[Detection] = []
    while remaining:
        anchor, label, confidence = remaining.pop(0)
        group = [anchor]
        ungrouped: list[Detection] = []
        for box, candidate_label, candidate_confidence in remaining:
            if candidate_label == label and _boxes_are_adjacent(
                anchor, box, MERGE_GAP_RATIO
            ):
                group.append(box)
                confidence = max(confidence, candidate_confidence)
            else:
                ungrouped.append((box, candidate_label, candidate_confidence))
        remaining = ungrouped
        merged.append(
            (
                (
                    min(box[0] for box in group),
                    min(box[1] for box in group),
                    max(box[2] for box in group),
                    max(box[3] for box in group),
                ),
                label,
                confidence,
            )
        )
    return merged


def _overlap_over_smaller(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    intersection = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])) * max(
        0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    )
    smaller_area = min(_box_area(box_a), _box_area(box_b))
    return intersection / smaller_area if smaller_area else 0.0


def _contains_center(
    outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]
) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return outer[0] <= center_x <= outer[2] and outer[1] <= center_y <= outer[3]


def _independent_boxes(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    iou_threshold: float,
) -> bool:
    if intersection_over_union(first, second) >= iou_threshold:
        return False
    first_center_x = (first[0] + first[2]) / 2
    first_center_y = (first[1] + first[3]) / 2
    second_center_x = (second[0] + second[2]) / 2
    second_center_y = (second[1] + second[3]) / 2
    separated_x = abs(first_center_x - second_center_x) >= 0.75 * max(
        first[2] - first[0], second[2] - second[0]
    )
    separated_y = abs(first_center_y - second_center_y) >= 0.75 * max(
        first[3] - first[1], second[3] - second[1]
    )
    return separated_x or separated_y


def _is_composite_detection(
    detection: Detection, candidates: list[Detection], iou_threshold: float
) -> bool:
    box, _, _ = detection
    area = _box_area(box)
    if not area:
        return False
    smaller = [
        candidate
        for candidate in candidates
        if candidate is not detection
        and _box_area(candidate[0]) < area * 0.6
        and _overlap_over_smaller(box, candidate[0]) >= 0.25
    ]
    if len(smaller) < 2:
        return False
    centers_x = [(candidate[0][0] + candidate[0][2]) / 2 for candidate in smaller]
    centers_y = [(candidate[0][1] + candidate[0][3]) / 2 for candidate in smaller]
    representatives = (
        smaller[centers_x.index(min(centers_x))],
        smaller[centers_x.index(max(centers_x))],
        smaller[centers_y.index(min(centers_y))],
        smaller[centers_y.index(max(centers_y))],
    )
    return any(
        _independent_boxes(first[0], second[0], iou_threshold)
        for index, first in enumerate(representatives)
        for second in representatives[index + 1 :]
    )


def suppress_overlaps(
    detections: list[Detection],
    group_rate: float,
) -> list[Detection]:
    kept: list[Detection] = []
    for detection in sorted(
        detections, key=lambda item: (_box_area(item[0]), -item[2])
    ):
        if all(
            detection[1] != previous[1]
            or intersection_over_union(detection[0], previous[0]) < group_rate
            for previous in kept
        ):
            kept.append(detection)
    kept = [
        detection
        for detection in kept
        if not _is_composite_detection(detection, kept, group_rate)
    ]
    return _merge_adjacent_detections(kept)


def _position_count(length: int, window: int, stride: int) -> int:
    if length <= window:
        return 1
    last_position = length - window
    regular_count = last_position // stride + 1
    return regular_count + int((regular_count - 1) * stride != last_position)


def _axis_positions(length: int, window: int, stride: int, limit: int) -> list[int]:
    if length <= window:
        return [0]
    last_position = length - window
    regular_count = last_position // stride + 1
    count = regular_count + int((regular_count - 1) * stride != last_position)
    if count <= limit:
        positions = [index * stride for index in range(regular_count)]
        if positions[-1] != last_position:
            positions.append(last_position)
        return positions
    if limit <= 0:
        return []
    if limit == 1:
        return [last_position // 2]
    sampled_indices = [
        round(index * (count - 1) / (limit - 1)) for index in range(limit)
    ]
    return [
        min(last_position, position_index * stride)
        if position_index < regular_count
        else last_position
        for position_index in sampled_indices
    ]


def window_positions(length: int, window: int, stride: int) -> list[int]:
    if length < 1 or window < 1 or stride < 1:
        raise ValueError("Długość, rozmiar okna i stride muszą być dodatnie.")
    return _axis_positions(
        length, window, stride, _position_count(length, window, stride)
    )


def _allocate_scale_budgets(counts: list[int], max_windows: int) -> list[int]:
    budgets = [0] * len(counts)
    total = min(sum(counts), max_windows)
    allocated = 0
    while allocated < total:
        for index, count in enumerate(counts):
            if budgets[index] < count:
                budgets[index] += 1
                allocated += 1
                if allocated == total:
                    break
    return budgets


def _scale_window_sizes(
    image_size: tuple[int, int],
    model_image_size: tuple[int, int],
    scales: tuple[float, ...],
    window_width: int | None,
    window_height: int | None,
) -> list[tuple[int, int]]:
    image_width, image_height = image_size
    model_height, model_width = model_image_size
    aspect_ratio = model_width / model_height
    if window_width is not None and window_height is not None:
        reference_width = min(image_width, window_width)
        reference_height = min(image_height, window_height)
    elif window_width is not None:
        reference_width = min(image_width, window_width)
        reference_height = min(image_height, round(reference_width / aspect_ratio))
    elif window_height is not None:
        reference_height = min(image_height, window_height)
        reference_width = min(image_width, round(reference_height * aspect_ratio))
    else:
        reference_height = min(image_height, image_width / aspect_ratio)
        reference_width = min(image_width, reference_height * aspect_ratio)

    sizes: list[tuple[int, int]] = []
    for scale in scales:
        size = (
            max(1, min(image_width, round(reference_width * scale))),
            max(1, min(image_height, round(reference_height * scale))),
        )
        if size not in sizes:
            sizes.append(size)
    return sizes


def _scale_positions(length: int, window: int, stride: int, limit: int) -> list[int]:
    count = _position_count(length, window, stride)
    return _axis_positions(length, window, stride, min(count, limit))


def generate_window_boxes(
    image_size: tuple[int, int],
    model_image_size: tuple[int, int],
    effort: int | str = 2,
    max_windows: int | None = None,
    window_width: int | None = None,
    window_height: int | None = None,
    stride: int | None = None,
) -> list[tuple[int, int, int, int]]:
    if isinstance(effort, str):
        if effort not in EFFORT_ALIASES:
            raise ValueError(f"Nieznany poziom effortu: {effort}")
        effort_level = EFFORT_ALIASES[effort]
    else:
        effort_level = effort
    if effort_level not in EFFORT_SETTINGS:
        raise ValueError(f"Nieznany poziom effortu: {effort}")
    if min(image_size) < 1 or min(model_image_size) < 1:
        raise ValueError("Wymiary obrazu muszą być dodatnie.")
    if window_width is not None and window_width < 1:
        raise ValueError("Szerokość okna musi być dodatnia.")
    if window_height is not None and window_height < 1:
        raise ValueError("Wysokość okna musi być dodatnia.")
    if stride is not None and stride < 1:
        raise ValueError("Stride musi być dodatni.")

    scales, stride_fraction, default_max_windows = EFFORT_SETTINGS[effort_level]
    budget = default_max_windows if max_windows is None else max_windows
    if budget < 1:
        raise ValueError("Maksymalna liczba okien musi być dodatnia.")

    sizes = _scale_window_sizes(
        image_size, model_image_size, scales, window_width, window_height
    )
    strides = [
        (stride, stride)
        if stride is not None
        else (
            max(1, round(width * stride_fraction)),
            max(1, round(height * stride_fraction)),
        )
        for width, height in sizes
    ]
    counts = [
        _position_count(image_size[0], size[0], stride[0])
        * _position_count(image_size[1], size[1], stride[1])
        for size, stride in zip(sizes, strides)
    ]
    scale_budgets = _allocate_scale_budgets(counts, budget)

    boxes: list[tuple[int, int, int, int]] = []
    for (width, height), (stride_x, stride_y), scale_budget in zip(
        sizes, strides, scale_budgets
    ):
        if not scale_budget:
            continue
        x_count = _position_count(image_size[0], width, stride_x)
        y_count = _position_count(image_size[1], height, stride_y)
        x_limit = min(
            x_count,
            scale_budget,
            max(1, int(sqrt(scale_budget * x_count / y_count))),
        )
        y_limit = min(y_count, max(1, scale_budget // x_limit))
        if x_limit * y_limit < scale_budget and x_limit < x_count:
            x_limit = min(x_count, scale_budget // y_limit)
        xs = _scale_positions(image_size[0], width, stride_x, x_limit)
        ys = _scale_positions(image_size[1], height, stride_y, y_limit)
        boxes.extend(
            (left, top, left + width, top + height)
            for top in ys
            for left in xs
        )
    return boxes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wykrywa ubrania metodą sliding window.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("detection_result.jpg"))
    parser.add_argument("--window-width", type=int)
    parser.add_argument("--window-height", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--effort", type=int, choices=tuple(EFFORT_SETTINGS), default=2)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--group-rate", type=float, default=0.3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Wybrano CUDA, ale GPU nie jest dostępne.")
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    checkpoint = torch.load(args.model, map_location=device)
    classes: list[str] = checkpoint["classes"]
    model = ClothingCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image = Image.open(args.image).convert("RGB")
    image_size = tuple(checkpoint.get("image_size", (80, 60)))
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    boxes = generate_window_boxes(
        (image.width, image.height),
        image_size,
        effort=args.effort,
        max_windows=args.max_windows,
        window_width=args.window_width,
        window_height=args.window_height,
        stride=args.stride,
    )
    detections: list[Detection] = []
    with torch.inference_mode():
        for start in range(0, len(boxes), 64):
            batch_boxes = boxes[start : start + 64]
            batch = torch.stack(
                [transform(image.crop(box)) for box in batch_boxes]
            ).to(device)
            probabilities = model(batch).softmax(dim=1)
            values, indices = probabilities.max(dim=1)
            for box, value, index in zip(
                batch_boxes, values.cpu(), indices.cpu()
            ):
                if value.item() >= args.threshold:
                    detections.append(
                        (box, classes[index.item()], value.item())
                    )
    detections = suppress_overlaps(detections, args.group_rate)
    draw = ImageDraw.Draw(image)
    for (left, top, right, bottom), label, confidence in detections:
        draw.rectangle((left, top, right, bottom), outline="red", width=3)
        draw.text((left + 4, top + 4), f"{label} {confidence:.2f}", fill="red")
    image.save(args.output)
    print(f"Wykrycia: {len(detections)}; zapisano: {args.output.resolve()}")


if __name__ == "__main__":
    main()
