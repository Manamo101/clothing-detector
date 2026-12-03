import unittest

from sliding_window import generate_window_boxes, suppress_overlaps, window_positions


class SlidingWindowTests(unittest.TestCase):
    def test_positions_cover_image_edges_and_accept_oversized_windows(self) -> None:
        self.assertEqual(window_positions(100, 30, 25), [0, 25, 50, 70])
        self.assertEqual(window_positions(20, 30, 5), [0])

    def test_multiscale_boxes_fit_image_and_respect_budget(self) -> None:
        boxes = generate_window_boxes(
            image_size=(1200, 900),
            model_image_size=(256, 192),
            effort="balanced",
            max_windows=75,
        )

        self.assertGreater(len(boxes), 1)
        self.assertLessEqual(len(boxes), 75)
        self.assertGreater(
            len(
                {
                    (right - left, bottom - top)
                    for left, top, right, bottom in boxes
                }
            ),
            1,
        )
        for left, top, right, bottom in boxes:
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(right, 1200)
            self.assertLessEqual(bottom, 900)

    def test_window_sizes_scale_with_image_resolution(self) -> None:
        small_image = generate_window_boxes(
            (640, 480), (256, 192), max_windows=100
        )
        large_image = generate_window_boxes(
            (1280, 960), (256, 192), max_windows=100
        )
        small_max_width = max(right - left for left, _, right, _ in small_image)
        large_max_width = max(right - left for left, _, right, _ in large_image)

        self.assertAlmostEqual(small_max_width / 640, large_max_width / 1280)

    def test_effort_levels_increase_search_density(self) -> None:
        counts = [
            len(generate_window_boxes((640, 480), (256, 192), effort=effort))
            for effort in ("fast", "balanced", "thorough")
        ]

        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_larger_composite_box_does_not_replace_two_small_detections(self) -> None:
        small_left = ((5, 15, 95, 85), "Shirts", 0.88)
        small_right = ((105, 15, 195, 85), "Shirts", 0.86)
        large_same_class = ((0, 0, 200, 100), "Shirts", 0.99)
        large_other_class = ((0, 0, 200, 100), "Jeans", 0.98)

        detections = suppress_overlaps(
            [large_same_class, large_other_class, small_left, small_right], 0.3
        )

        self.assertEqual(detections, [small_left, small_right])

    def test_partial_detection_at_image_edge_is_not_rejected(self) -> None:
        partial_crop_detection = ((0, 0, 40, 60), "Backpacks", 0.9)
        larger_candidate = ((0, 0, 200, 100), "Backpacks", 0.99)

        self.assertEqual(
            suppress_overlaps([larger_candidate, partial_crop_detection], 0.3),
            [partial_crop_detection, larger_candidate],
        )

    def test_invalid_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_window_boxes(
                image_size=(640, 480),
                model_image_size=(256, 192),
                max_windows=0,
            )


if __name__ == "__main__":
    unittest.main()
