import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.services.analyzer import SheetMusicAnalyzer
from oemer import ete as oemer_ete
from oemer import inference as oemer_inference


class AnalyzerSummaryTests(unittest.TestCase):
    def test_build_summary_metadata_counts_only_target_items(self):
        items = [
            {"type": "chord", "page": 1, "label": "C"},
            {"type": "chord", "page": 1, "label": "G7"},
            {"type": "barline", "page": 1, "label": "Barline"},
            {"type": "time_signature", "page": 1, "label": "4/4"},
        ]
        systems = [
            {"page": 1, "system": 1, "track_count": 2, "bbox": [0, 0, 1, 0.5]},
        ]

        summary = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Full OMR + Text")

        self.assertEqual(
            summary,
            {
                "engine": "Full OMR + Text",
                "pages": "1",
                "systems": "1",
                "notes": "0",
                "rests": "0",
                "clefs": "0",
                "accidentals": "0",
                "key_signatures": "0",
                "barlines": "1",
                "chords": "2",
                "time_signature": "4/4",
            },
        )

    def test_collect_systems_keeps_absolute_boxes_before_normalization(self):
        staffs = [
            SimpleNamespace(group=0, x_left=10, y_upper=20, x_right=90, y_lower=60),
            SimpleNamespace(group=0, x_left=12, y_upper=70, x_right=92, y_lower=110),
            SimpleNamespace(group=1, x_left=15, y_upper=140, x_right=88, y_lower=180),
        ]

        systems = SheetMusicAnalyzer._collect_systems(staffs)

        self.assertEqual(
            systems,
            [
                {
                    "system": 1,
                    "track_count": 2,
                    "bbox": [10.0, 20.0, 92.0, 110.0],
                },
                {
                    "system": 2,
                    "track_count": 1,
                    "bbox": [15.0, 140.0, 88.0, 180.0],
                },
            ],
        )

    def test_assign_items_to_systems_uses_vertical_position(self):
        systems = [
            {"page": 1, "system": 1, "track_count": 2, "bbox": [0.1, 0.1, 0.9, 0.45]},
            {"page": 1, "system": 2, "track_count": 2, "bbox": [0.1, 0.55, 0.9, 0.9]},
        ]
        items = [
            {"type": "chord", "label": "C", "bbox": [0.2, 0.16, 0.24, 0.2], "page": 1, "system": None, "group": None, "track": None, "details": None},
            {"type": "time_signature", "label": "4/4", "bbox": [0.12, 0.62, 0.16, 0.7], "page": 1, "system": None, "group": None, "track": None, "details": None},
        ]

        assigned = SheetMusicAnalyzer._assign_items_to_systems(items, systems)

        self.assertEqual(assigned[0]["system"], 1)
        self.assertEqual(assigned[1]["system"], 2)

    def test_tokenize_text_chunk_splits_and_cleans_tokens(self):
        tokens = SheetMusicAnalyzer._tokenize_text_chunk(" C,   Dm7   G7 | ")
        self.assertEqual(tokens, ["C", "Dm7", "G7"])

    def test_pick_best_time_signature_prefers_top_left_candidate(self):
        candidates = [
            {"type": "time_signature", "label": "3/4", "bbox": [0.62, 0.5, 0.66, 0.58]},
            {"type": "time_signature", "label": "4/4", "bbox": [0.12, 0.18, 0.15, 0.24]},
        ]
        picked = SheetMusicAnalyzer._pick_best_time_signature(candidates)
        self.assertEqual(picked["label"], "4/4")

    def test_normalize_omr_image_inverts_dark_background_input(self):
        source = Image.new("RGBA", (12, 12), (20, 20, 20, 255))
        for x in range(3, 9):
            for y in range(5, 7):
                source.putpixel((x, y), (245, 245, 245, 255))

        normalized = SheetMusicAnalyzer._normalize_omr_image(source)

        self.assertEqual(normalized.mode, "RGB")
        grayscale = np.array(normalized.convert("L"))
        self.assertGreater(float(np.median(grayscale)), 150.0)

    def test_remap_page_payload_maps_cropped_bbox_back_to_full_page(self):
        payload = [
            {"type": "note", "bbox": [0.25, 0.2, 0.75, 0.8], "page": 1},
        ]

        remapped = SheetMusicAnalyzer._remap_page_payload(payload, (100, 50, 300, 250), (400, 400))

        self.assertEqual(remapped[0]["bbox"], [0.375, 0.225, 0.625, 0.525])

    def test_build_measures_groups_close_chords_when_barlines_are_missing(self):
        systems = [
            {"page": 1, "system": 1, "track_count": 1, "bbox": [0.05, 0.1, 0.95, 0.32]},
        ]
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
        self.assertEqual(measures[1]["chords"], ["Dm7"])
        self.assertEqual(measures[2]["chords"], ["Gm7"])
        self.assertEqual(measures[3]["chords"], ["F/A", "C7sus4"])

    def test_extract_pdf_page_items_preserves_omr_results_when_text_extraction_fails(self):
        page = SimpleNamespace()
        omr_items = [
            {"type": "note", "label": "quarter", "bbox": [0.2, 0.2, 0.3, 0.4], "page": 1, "system": None, "group": None, "track": None, "details": None},
        ]
        systems = [
            {"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 1.0]},
        ]

        with patch.object(SheetMusicAnalyzer, "_extract_pdf_text_items", side_effect=RuntimeError("text failed")):
            with patch.object(SheetMusicAnalyzer, "_extract_full_score_from_pdf_page", return_value=(omr_items, systems)):
                items, result_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, 1)

        self.assertEqual(result_systems, systems)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["type"], "note")
        self.assertEqual(items[0]["system"], 1)

    def test_extract_pdf_page_items_falls_back_to_text_only_with_precomputed_text(self):
        page = SimpleNamespace()
        text_items = [
            {"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": None, "group": None, "track": None, "details": None},
        ]
        text_only_systems = [
            {"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.5]},
        ]
        text_only_items = [
            {"type": "chord", "label": "C", "bbox": [0.2, 0.2, 0.3, 0.24], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
        ]

        with patch.object(SheetMusicAnalyzer, "_extract_pdf_text_items", return_value=text_items):
            with patch.object(SheetMusicAnalyzer, "_extract_full_score_from_pdf_page", side_effect=RuntimeError("omr failed")):
                with patch.object(
                    SheetMusicAnalyzer,
                    "_extract_pdf_page_text_only",
                    return_value=(text_only_items, text_only_systems),
                ) as text_only_mock:
                    items, result_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, 1)

        self.assertEqual(items, text_only_items)
        self.assertEqual(result_systems, text_only_systems)
        text_only_mock.assert_called_once_with(page, 1, text_items=text_items)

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
                "_extract_full_score_from_pdf_page",
                side_effect=[
                    (
                        [{"type": "note", "label": "quarter", "bbox": [0.1, 0.1, 0.2, 0.2], "page": 1, "system": 1, "group": 0, "track": None, "details": None}],
                        [{"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.4]}],
                    ),
                    RuntimeError("page failed"),
                ],
            ):
                items, metadata, systems, measures = SheetMusicAnalyzer.extract_omr_from_pdf("/tmp/demo.pdf")

        self.assertEqual(len(items), 1)
        self.assertEqual(len(systems), 1)
        self.assertEqual(metadata["engine"], "Full OMR")
        self.assertEqual(metadata["notes"], "1")
        self.assertTrue(isinstance(measures, list))

    def test_extract_preview_from_image_builds_preview_systems(self):
        text_items = [
            {"type": "chord", "label": "Am7", "bbox": [0.1, 0.1, 0.2, 0.16], "page": 1, "system": None, "group": None, "track": None, "details": None},
        ]

        class FakeImage:
            size = (400, 200)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with patch("app.services.analyzer.Image.open", return_value=FakeImage()):
            with patch.object(SheetMusicAnalyzer, "_extract_image_text_items", return_value=text_items):
                with patch.object(SheetMusicAnalyzer, "_detect_systems_from_chords", return_value=[(20, 80)]):
                    items, metadata, systems, measures = SheetMusicAnalyzer.extract_preview_from_image("/tmp/demo.png")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["system"], 1)
        self.assertEqual(len(systems), 1)
        self.assertEqual(metadata["engine"], "OCR Preview")
        self.assertEqual(measures, [])

    def test_infer_systems_from_omr_items_uses_groups_when_staffs_missing(self):
        item_one = SimpleNamespace(bbox=[10, 20, 30, 40], group=0, track=0)
        item_two = SimpleNamespace(bbox=[15, 25, 35, 50], group=0, track=1)
        item_three = SimpleNamespace(bbox=[50, 60, 90, 120], group=1, track=None)

        systems = SheetMusicAnalyzer._infer_systems_from_omr_items([item_one, item_two, item_three])

        self.assertEqual(len(systems), 2)
        self.assertEqual(systems[0]["system"], 1)
        self.assertEqual(systems[0]["track_count"], 2)
        self.assertEqual(systems[0]["bbox"], [10.0, 20.0, 35.0, 50.0])
        self.assertEqual(systems[1]["system"], 2)
        self.assertEqual(systems[1]["track_count"], 1)

    def test_extract_omr_from_image_returns_omr_items_only(self):
        omr_items = [
            {"type": "rest", "label": "quarter_rest", "bbox": [0.1, 0.2, 0.16, 0.28], "page": 1, "system": 1, "group": 0, "track": None, "details": None},
        ]
        systems = [
            {"page": 1, "system": 1, "track_count": 1, "bbox": [0.0, 0.0, 1.0, 0.4]},
        ]

        with patch.object(SheetMusicAnalyzer, "_extract_full_score_with_omr", return_value=(omr_items, systems)):
            items, metadata, result_systems, measures = SheetMusicAnalyzer.extract_omr_from_image("/tmp/demo.png")

        self.assertEqual(items, omr_items)
        self.assertEqual(result_systems, systems)
        self.assertEqual(metadata["engine"], "Full OMR")
        self.assertEqual(metadata["rests"], "1")
        self.assertTrue(isinstance(measures, list))

    def test_patch_oemer_runtime_replaces_all_inference_entrypoints(self):
        original_ete_inference = oemer_ete.inference
        original_base_inference = oemer_inference.inference
        try:
            SheetMusicAnalyzer._patch_oemer_runtime()
            self.assertIs(oemer_ete.inference, SheetMusicAnalyzer._cpu_inference)
            self.assertIs(oemer_inference.inference, SheetMusicAnalyzer._cpu_inference)
        finally:
            oemer_ete.inference = original_ete_inference
            oemer_inference.inference = original_base_inference


if __name__ == "__main__":
    unittest.main()
