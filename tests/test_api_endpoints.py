import os
import tempfile
import unittest
from unittest.mock import patch

from app.api.endpoints import (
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
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            file_path = handle.name

        empty_final_payload = (
            [],
            {"engine": "Full OMR", "pages": "1"},
            [],
            [],
        )

        with patch("app.api.endpoints._select_analysis_functions", return_value=(None, lambda _: empty_final_payload)):
            _run_analysis_task("task-omr", file_path, ".png")

        task = tasks["task-omr"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertEqual(task["error"], "Empty OMR result")
        self.assertFalse(os.path.exists(file_path))

    def test_run_analysis_task_marks_failure_when_omr_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            file_path = handle.name

        with patch("app.api.endpoints._select_analysis_functions", return_value=(None, lambda _: (_ for _ in ()).throw(RuntimeError("omr failed")))):
            _run_analysis_task("task-omr", file_path, ".png")

        task = tasks["task-omr"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertEqual(task["error"], "omr failed")
        self.assertFalse(os.path.exists(file_path))


if __name__ == "__main__":
    unittest.main()
