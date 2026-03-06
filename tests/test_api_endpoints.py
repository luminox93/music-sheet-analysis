import unittest
from unittest.mock import patch

from app.api.endpoints import (
    _reduce_to_chord_analysis,
    _run_analysis_task,
    _select_analysis_functions,
    tasks,
)
from app.services.analyzer import SheetMusicAnalyzer


class ApiEndpointSelectionTests(unittest.TestCase):
    def tearDown(self):
        tasks.clear()

    def test_select_analysis_functions_for_pdf_uses_omr_only(self):
        preview_fn, final_fn = _select_analysis_functions(".pdf")

        self.assertIsNone(preview_fn)
        self.assertIs(final_fn, SheetMusicAnalyzer.extract_omr_from_pdf)

    def test_select_analysis_functions_for_image_uses_omr_only(self):
        preview_fn, final_fn = _select_analysis_functions(".png")

        self.assertIsNone(preview_fn)
        self.assertIs(final_fn, SheetMusicAnalyzer.extract_omr_from_image)

    def test_select_analysis_functions_for_unknown_extension_returns_none(self):
        preview_fn, final_fn = _select_analysis_functions(".txt")

        self.assertIsNone(preview_fn)
        self.assertIsNone(final_fn)

    def test_run_analysis_task_fails_when_final_result_is_empty(self):
        empty_final_payload = (
            [],
            {"engine": "Full OMR", "pages": "1"},
            [],
            [],
        )

        with patch("app.api.endpoints._select_analysis_functions", return_value=(None, lambda _: empty_final_payload)):
            _run_analysis_task("task-omr", b"fake-image", ".png")

        task = tasks["task-omr"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertEqual(task["error"], "Empty analysis result")

    def test_run_analysis_task_marks_failure_when_omr_raises(self):
        with patch("app.api.endpoints._select_analysis_functions", return_value=(None, lambda _: (_ for _ in ()).throw(RuntimeError("omr failed")))):
            _run_analysis_task("task-omr", b"fake-image", ".png")

        task = tasks["task-omr"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertEqual(task["error"], "omr failed")

    def test_reduce_to_chord_analysis_keeps_chords_and_vertical_lines(self):
        items = [
            {"type": "chord", "label": "C"},
            {"type": "vertical_line", "label": "VerticalLine", "details": {"color": "#64748b", "profile": "short-thin"}},
            {"type": "barline", "label": "Barline"},
            {"type": "note", "label": "QUARTER"},
        ]
        metadata = {
            "engine": "Full OMR + Text",
            "pages": "1",
            "systems": "1",
            "notes": "1",
            "rests": "0",
            "clefs": "0",
            "accidentals": "0",
            "key_signatures": "0",
            "barlines": "1",
            "chords": "1",
            "time_signature": "4/4",
        }

        reduced_items, reduced_metadata = _reduce_to_chord_analysis(items, metadata)

        self.assertEqual(
            reduced_items,
            [
                {"type": "chord", "label": "C"},
                {"type": "vertical_line", "label": "VerticalLine", "details": {"color": "#64748b", "profile": "short-thin"}},
            ],
        )
        self.assertEqual(reduced_metadata["notes"], "0")
        self.assertEqual(reduced_metadata["barlines"], "0")
        self.assertEqual(reduced_metadata["chords"], "1")
        self.assertEqual(reduced_metadata["vertical_lines"], "1")


if __name__ == "__main__":
    unittest.main()
