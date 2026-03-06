import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.analyzer import SheetMusicAnalyzer


class AnalyzerSummaryTests(unittest.TestCase):
    def test_build_summary_metadata_counts_target_items(self):
        items = [
            {"type": "chord", "page": 1, "label": "C"},
            {"type": "chord", "page": 1, "label": "G7"},
            {"type": "barline", "page": 1, "label": "Barline"},
            {"type": "time_signature", "page": 1, "label": "4/4"},
        ]
        systems = [{"page": 1, "system": 1, "track_count": 1, "bbox": [0, 0, 1, 0.5]}]

        summary = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="PDF Vector + Text")

        self.assertEqual(summary["engine"], "PDF Vector + Text")
        self.assertEqual(summary["systems"], "1")
        self.assertEqual(summary["barlines"], "1")
        self.assertEqual(summary["chords"], "2")
        self.assertEqual(summary["time_signature"], "4/4")

    def test_collect_systems_keeps_absolute_boxes(self):
        staffs = [
            SimpleNamespace(group=0, x_left=10, y_upper=20, x_right=90, y_lower=60),
            SimpleNamespace(group=0, x_left=12, y_upper=70, x_right=92, y_lower=110),
            SimpleNamespace(group=1, x_left=15, y_upper=140, x_right=88, y_lower=180),
        ]

        systems = SheetMusicAnalyzer._collect_systems(staffs)

        self.assertEqual(len(systems), 3)
        self.assertEqual(systems[0]["bbox"], [10.0, 20.0, 90.0, 60.0])
        self.assertEqual(systems[1]["bbox"], [12.0, 70.0, 92.0, 110.0])
        self.assertEqual(systems[2]["bbox"], [15.0, 140.0, 88.0, 180.0])

    def test_assign_items_to_systems_uses_vertical_position(self):
        systems = [
            {"page": 1, "system": 1, "track_count": 1, "bbox": [0.1, 0.1, 0.9, 0.45]},
            {"page": 1, "system": 2, "track_count": 1, "bbox": [0.1, 0.55, 0.9, 0.9]},
        ]
        items = [
            {"type": "chord", "label": "C", "bbox": [0.2, 0.16, 0.24, 0.2], "page": 1, "system": None, "group": None, "track": None, "details": None},
            {"type": "time_signature", "label": "4/4", "bbox": [0.12, 0.62, 0.16, 0.7], "page": 1, "system": None, "group": None, "track": None, "details": None},
        ]

        assigned = SheetMusicAnalyzer._assign_items_to_systems(items, systems)

        self.assertEqual(assigned[0]["system"], 1)
        self.assertEqual(assigned[1]["system"], 2)

    def test_pick_best_time_signature_prefers_top_left_candidate(self):
        candidates = [
            {"type": "time_signature", "label": "3/4", "bbox": [0.62, 0.5, 0.66, 0.58]},
            {"type": "time_signature", "label": "4/4", "bbox": [0.12, 0.18, 0.15, 0.24]},
        ]

        picked = SheetMusicAnalyzer._pick_best_time_signature(candidates)

        self.assertEqual(picked["label"], "4/4")

    def test_remap_page_payload_maps_cropped_bbox_back_to_full_page(self):
        payload = [{"type": "vertical_line", "bbox": [0.25, 0.2, 0.75, 0.8], "page": 1}]

        remapped = SheetMusicAnalyzer._remap_page_payload(payload, (100, 50, 300, 250), (400, 400))

        self.assertEqual(remapped[0]["bbox"], [0.375, 0.225, 0.625, 0.525])

    def test_build_measures_groups_close_chords_when_barlines_are_missing(self):
        systems = [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.05, 0.1, 0.95, 0.32]}]
        items = [
            {"type": "chord", "label": "F", "bbox": [0.12, 0.11, 0.16, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
            {"type": "chord", "label": "Dm7", "bbox": [0.31, 0.11, 0.36, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
            {"type": "chord", "label": "Gm7", "bbox": [0.52, 0.11, 0.57, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
            {"type": "chord", "label": "F/A", "bbox": [0.74, 0.11, 0.79, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
            {"type": "chord", "label": "C7sus4", "bbox": [0.82, 0.11, 0.89, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
        ]

        measures = SheetMusicAnalyzer._build_measures(items, systems)

        self.assertEqual(len(measures), 4)
        self.assertEqual(measures[0]["chords"], ["F"])
        self.assertEqual(measures[3]["chords"], ["F/A", "C7sus4"])

    def test_extract_pdf_page_items_preserves_vector_results_when_text_extraction_fails(self):
        page = SimpleNamespace()
        vector_items = [
            {"type": "vertical_line", "label": "VerticalLine", "bbox": [0.2, 0.2, 0.205, 0.4], "page": 1, "system": None, "group": None, "track": None, "details": {"profile": "medium-thin"}},
        ]
        systems = [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 1.0]}]

        with patch.object(SheetMusicAnalyzer, "_extract_pdf_text_items", side_effect=RuntimeError("text failed")):
            with patch.object(SheetMusicAnalyzer, "_extract_full_score_from_pdf_page", return_value=(vector_items, systems)):
                items, result_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, 1)

        self.assertEqual(result_systems, systems)
        self.assertEqual(items[0]["type"], "vertical_line")
        self.assertEqual(items[0]["system"], 1)

    def test_extract_pdf_page_items_falls_back_to_text_only_with_precomputed_text(self):
        page = SimpleNamespace()
        text_items = [{"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": None, "group": None, "track": None, "details": None}]
        text_only_systems = [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.5]}]
        text_only_items = [{"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": 1, "group": 0, "track": None, "details": None}]

        with patch.object(SheetMusicAnalyzer, "_extract_pdf_text_items", return_value=text_items):
            with patch.object(SheetMusicAnalyzer, "_extract_full_score_from_pdf_page", side_effect=RuntimeError("vector failed")):
                with patch.object(SheetMusicAnalyzer, "_extract_pdf_page_text_only", return_value=(text_only_items, text_only_systems)) as text_only_mock:
                    items, result_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, 1)

        self.assertEqual(items, text_only_items)
        self.assertEqual(result_systems, text_only_systems)
        text_only_mock.assert_called_once_with(page, 1, text_items=text_items)

    def test_extract_pdf_page_items_keeps_vertical_lines_when_staff_detection_fails(self):
        page = SimpleNamespace()
        text_items = [{"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": None, "group": None, "track": None, "details": None}]
        vector_items = [{"type": "vertical_line", "label": "VerticalLine", "bbox": [0.4, 0.1, 0.402, 0.8], "page": 1, "system": None, "group": None, "track": None, "details": {"profile": "long-thin"}}]
        text_only_systems = [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.5]}]
        text_only_items = [{"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": 1, "group": 0, "track": None, "details": None}]

        with patch.object(SheetMusicAnalyzer, "_extract_pdf_text_items", return_value=text_items):
            with patch.object(SheetMusicAnalyzer, "_extract_full_score_from_pdf_page", return_value=(vector_items, [])):
                with patch.object(SheetMusicAnalyzer, "_extract_pdf_page_text_only", return_value=(text_only_items, text_only_systems)):
                    items, result_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, 1)

        self.assertEqual(result_systems, text_only_systems)
        self.assertEqual(len(items), 2)
        self.assertTrue(any(item["type"] == "vertical_line" for item in items))

    def test_extract_preview_from_pdf_uses_text_only_path_for_each_page(self):
        page_one = SimpleNamespace()
        page_two = SimpleNamespace()

        class FakeDoc:
            def __iter__(self):
                return iter([page_one, page_two])

            def close(self):
                return None

        with patch("app.services.analyzer.fitz.open", return_value=FakeDoc()):
            with patch.object(
                SheetMusicAnalyzer,
                "_extract_pdf_page_text_only",
                side_effect=[
                    (
                        [{"type": "chord", "label": "C", "bbox": [0.1, 0.1, 0.2, 0.16], "page": 1, "system": 1, "group": 0, "track": None, "details": None}],
                        [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.4]}],
                    ),
                    (
                        [{"type": "chord", "label": "G7", "bbox": [0.1, 0.5, 0.2, 0.56], "page": 2, "system": 1, "group": 0, "track": None, "details": None}],
                        [{"page": 2, "system": 1, "track_count": 1, "bbox": [0.0, 0.4, 1.0, 0.8]}],
                    ),
                ],
            ):
                items, metadata, systems, measures = SheetMusicAnalyzer.extract_preview_from_pdf("/tmp/demo.pdf")

        self.assertEqual(len(items), 2)
        self.assertEqual(len(systems), 2)
        self.assertEqual(metadata["engine"], "PDF Text Preview")
        self.assertEqual(metadata["chords"], "2")
        self.assertEqual(measures, [])

    def test_extract_omr_from_pdf_keeps_successful_pages_only(self):
        page_one = SimpleNamespace()
        page_two = SimpleNamespace()

        class FakeDoc:
            def __iter__(self):
                return iter([page_one, page_two])

            def close(self):
                return None

        with patch("app.services.analyzer.fitz.open", return_value=FakeDoc()):
            with patch.object(
                SheetMusicAnalyzer,
                "_extract_pdf_page_items",
                side_effect=[
                    (
                        [{"type": "vertical_line", "label": "VerticalLine", "bbox": [0.1, 0.1, 0.102, 0.2], "page": 1, "system": 1, "group": 0, "track": None, "details": {"profile": "short-thin"}}],
                        [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.4]}],
                    ),
                    RuntimeError("page failed"),
                ],
            ):
                items, metadata, systems, measures = SheetMusicAnalyzer.extract_omr_from_pdf("/tmp/demo.pdf")

        self.assertEqual(len(items), 1)
        self.assertEqual(len(systems), 1)
        self.assertEqual(metadata["engine"], "PDF Vector + Text")
        self.assertEqual(metadata["pages"], "1")
        self.assertTrue(isinstance(measures, list))

    def test_extract_preview_from_image_builds_preview_systems(self):
        text_items = [{"type": "chord", "label": "Am7", "bbox": [0.1, 0.1, 0.2, 0.16], "page": 1, "system": None, "group": None, "track": None, "details": None}]

        class FakeImage:
            size = (400, 200)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with patch("app.services.analyzer.Image.open", return_value=FakeImage()):
            with patch.object(SheetMusicAnalyzer, "_extract_image_text_items", return_value=text_items):
                with patch.object(SheetMusicAnalyzer, "_detect_systems_from_chords", return_value=[(20, 80)]):
                    items, metadata, systems, measures = SheetMusicAnalyzer.extract_preview_from_image(b"fake-image")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["system"], 1)
        self.assertEqual(len(systems), 1)
        self.assertEqual(metadata["engine"], "Image OCR")
        self.assertEqual(measures, [])

    def test_extract_omr_from_image_delegates_to_preview_path(self):
        payload = ([{"type": "chord", "label": "C"}], {"engine": "Image OCR"}, [{"page": 1, "system": 1, "track_count": 1, "bbox": [0, 0, 1, 1]}], [])

        with patch.object(SheetMusicAnalyzer, "extract_preview_from_image", return_value=payload) as preview_mock:
            result = SheetMusicAnalyzer.extract_omr_from_image(b"fake-image")

        self.assertEqual(result, payload)
        preview_mock.assert_called_once_with(b"fake-image")

    def test_extract_vertical_lines_uses_staff_height_for_single_staff_systems(self):
        page = SimpleNamespace(
            get_drawings=lambda: [
                {
                    "width": 1.0,
                    "items": [
                        (
                            "l",
                            SimpleNamespace(x=80.0, y=20.0),
                            SimpleNamespace(x=80.0, y=42.0),
                        ),
                    ],
                },
            ],
        )
        systems = [{"system": 1, "bbox": [10.0, 18.0, 180.0, 48.0]}]

        lines = SheetMusicAnalyzer._extract_vertical_lines_from_page(page, width=200.0, height=1000.0, systems=systems)

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["height"], 22.0)

    def test_vertical_line_profile_assigns_same_color_to_same_features(self):
        first = SheetMusicAnalyzer._describe_vertical_line({"height": 132.0, "thickness": 1.1})
        second = SheetMusicAnalyzer._describe_vertical_line({"height": 128.0, "thickness": 1.2})
        third = SheetMusicAnalyzer._describe_vertical_line({"height": 128.0, "thickness": 2.8})

        self.assertEqual(first["profile"], "long-thin")
        self.assertEqual(second["profile"], "long-thin")
        self.assertEqual(first["stroke_color"], second["stroke_color"])
        self.assertNotEqual(first["stroke_color"], third["stroke_color"])


if __name__ == "__main__":
    unittest.main()
