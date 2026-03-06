import os
import pickle
import re
import tempfile
import threading
import warnings
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import fitz
import numpy as np
import onnxruntime as rt
from PIL import Image, ImageFilter, ImageOps

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]

from oemer import ete as oemer_ete
from oemer import layers as oemer_layers
from oemer import inference as oemer_inference
from oemer.dewarp import dewarp, estimate_coords
from oemer.inference import resize_image
from oemer.note_group_extraction import extract as group_extract
from oemer.notehead_extraction import extract as note_extract
from oemer.rhythm_extraction import extract as rhythm_extract
from oemer.staffline_extraction import extract as staff_extract
from oemer.symbol_extraction import extract as symbol_extract
from oemer.symbol_extraction import gen_barlines, parse_barlines


class SheetMusicAnalyzer:
    NON_CHORD_MARKINGS = {"I", "V", "p", "f", "m", "C.", "T", "A", "B", "TAB"}
    CHORD_PATTERN = re.compile(r"^[A-G][b#]?(?:maj|min|m|M|dim|aug|sus|add|o|ø|alt)?(?:[\d\(\),#b\+alt|sus]+)?(?:\/[A-G][b#]?)?$")
    TS_PATTERN = re.compile(r"^\d{1,2}/\d{1,2}$")
    C_TIME_PATTERN = re.compile(r"^[C₵]$")
    META_LABELS = {
        "engine": "분석 엔진",
        "pages": "페이지",
        "systems": "시스템",
        "notes": "음표",
        "rests": "쉼표",
        "clefs": "음자리표",
        "accidentals": "임시표",
        "key_signatures": "조표",
        "barlines": "마디선",
        "chords": "코드",
        "time_signature": "박자",
    }
    TYPE_PRIORITY = {
        "time_signature": 0,
        "chord": 1,
        "barline": 2,
    }
    OMR_LOCK = threading.Lock()

    @staticmethod
    def extract_text_from_pdf(pdf_path: str):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(pdf_path)
        try:
            for page_index, page in enumerate(doc):
                page_number = page_index + 1
                page_items, page_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, page_number)
                items.extend(page_items)
                systems.extend(page_systems)
        finally:
            doc.close()

        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Full OMR + PDF Text")
        return items, metadata, systems, measures

    @staticmethod
    def extract_omr_from_pdf(pdf_path: str):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(pdf_path)
        try:
            for page_index, page in enumerate(doc):
                page_number = page_index + 1
                try:
                    page_items, page_systems = SheetMusicAnalyzer._extract_full_score_from_pdf_page(page, page_number)
                except Exception:
                    continue
                items.extend(page_items)
                systems.extend(page_systems)
        finally:
            doc.close()

        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Full OMR")
        return items, metadata, systems, measures

    @staticmethod
    def extract_preview_from_pdf(pdf_path: str):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(pdf_path)
        try:
            for page_index, page in enumerate(doc):
                page_number = page_index + 1
                page_items, page_systems = SheetMusicAnalyzer._extract_pdf_page_text_only(page, page_number)
                items.extend(page_items)
                systems.extend(page_systems)
        finally:
            doc.close()

        measures: List[Dict[str, Any]] = []
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="PDF Text Preview")
        return items, metadata, systems, measures

    @staticmethod
    def extract_text_from_image(image_path: str):
        omr_items, systems = SheetMusicAnalyzer._extract_full_score_with_omr(image_path, 1)
        text_items = SheetMusicAnalyzer._extract_image_text_items(image_path)
        items = SheetMusicAnalyzer._assign_items_to_systems(text_items + omr_items, systems)
        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Full OMR + Text")
        return items, metadata, systems, measures

    @staticmethod
    def extract_omr_from_image(image_path: str):
        items, systems = SheetMusicAnalyzer._extract_full_score_with_omr(image_path, 1)
        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Full OMR")
        return items, metadata, systems, measures

    @staticmethod
    def extract_preview_from_image(image_path: str):
        with Image.open(image_path) as image:
            width, height = image.size

        text_items = SheetMusicAnalyzer._extract_image_text_items(image_path)
        system_ranges = SheetMusicAnalyzer._detect_systems_from_chords(
            [item for item in text_items if item["type"] == "chord"],
            int(height),
        )
        systems = [
            {
                "page": 1,
                "system": index,
                "track_count": 1,
                "bbox": SheetMusicAnalyzer._normalize_bbox([0.0, y0, float(width), y1], float(width), float(height)),
            }
            for index, (y0, y1) in enumerate(system_ranges, start=1)
        ]
        items = SheetMusicAnalyzer._assign_items_to_systems(text_items, systems)
        measures: List[Dict[str, Any]] = []
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="OCR Preview")
        return items, metadata, systems, measures

    @staticmethod
    def _extract_pdf_page_items(page: fitz.Page, page_number: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        text_items: List[Dict[str, Any]] = []
        omr_items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []
        text_error: Optional[Exception] = None
        omr_error: Optional[Exception] = None

        try:
            text_items = SheetMusicAnalyzer._extract_pdf_text_items(page, page_number)
        except Exception as exc:
            text_error = exc

        try:
            omr_items, systems = SheetMusicAnalyzer._extract_full_score_from_pdf_page(page, page_number)
        except Exception as exc:
            omr_error = exc

        if systems:
            items = SheetMusicAnalyzer._assign_items_to_systems(text_items + omr_items, systems)
            return items, systems

        if text_items:
            return SheetMusicAnalyzer._extract_pdf_page_text_only(page, page_number, text_items=text_items)

        if text_error is not None:
            raise text_error
        if omr_error is not None:
            raise omr_error
        return [], []

    @staticmethod
    def _extract_pdf_page_text_only(
        page: fitz.Page,
        page_number: int,
        text_items: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        width = float(page.rect.width)
        height = float(page.rect.height)
        if text_items is None:
            text_items = SheetMusicAnalyzer._extract_pdf_text_items(page, page_number)
        raw_systems = SheetMusicAnalyzer._detect_pdf_systems(page, text_items, width, height)
        systems = [
            {
                "page": page_number,
                "system": system["system"],
                "track_count": system.get("track_count", 1),
                "bbox": SheetMusicAnalyzer._normalize_bbox(system["bbox"], width, height),
            }
            for system in raw_systems
        ]
        items = SheetMusicAnalyzer._assign_items_to_systems(text_items, systems)
        return items, systems

    @staticmethod
    def _extract_full_score_from_pdf_page(page: fitz.Page, page_number: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        pixmap = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        cropped_image, crop_box = SheetMusicAnalyzer._crop_pdf_music_region(image)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            cropped_image.save(handle.name)
            temp_path = handle.name
        try:
            items, systems = SheetMusicAnalyzer._extract_full_score_with_omr(temp_path, page_number, skip_deskew=True)
            return (
                SheetMusicAnalyzer._remap_page_payload(items, crop_box, image.size),
                SheetMusicAnalyzer._remap_page_payload(systems, crop_box, image.size),
            )
        finally:
            os.remove(temp_path)

    @staticmethod
    def _crop_pdf_music_region(image: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        width, height = image.size
        gray = np.array(image.convert("L"), dtype=np.uint8)
        dark = gray < 220

        row_counts = dark.sum(axis=1)
        col_counts = dark.sum(axis=0)

        row_indices = np.where(row_counts > max(24, int(width * 0.025)))[0]
        col_indices = np.where(col_counts > max(12, int(height * 0.01)))[0]
        if len(row_indices) == 0 or len(col_indices) == 0:
            return image, (0, 0, width, height)

        pad_x = max(24, width // 40)
        pad_y = max(24, height // 40)
        x0 = max(0, int(col_indices[0]) - pad_x)
        y0 = max(0, int(row_indices[0]) - pad_y)
        x1 = min(width, int(col_indices[-1]) + pad_x)
        y1 = min(height, int(row_indices[-1]) + pad_y)

        if (x1 - x0) < width * 0.45 or (y1 - y0) < height * 0.45:
            return image, (0, 0, width, height)
        return image.crop((x0, y0, x1, y1)), (x0, y0, x1, y1)

    @staticmethod
    def _remap_page_payload(
        payload: List[Dict[str, Any]],
        crop_box: Tuple[int, int, int, int],
        full_size: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        if not payload:
            return []

        crop_x0, crop_y0, crop_x1, crop_y1 = crop_box
        crop_width = max(1, crop_x1 - crop_x0)
        crop_height = max(1, crop_y1 - crop_y0)
        full_width, full_height = full_size

        remapped: List[Dict[str, Any]] = []
        for item in payload:
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                remapped.append(item)
                continue

            left = (crop_x0 + (bbox[0] * crop_width)) / full_width
            top = (crop_y0 + (bbox[1] * crop_height)) / full_height
            right = (crop_x0 + (bbox[2] * crop_width)) / full_width
            bottom = (crop_y0 + (bbox[3] * crop_height)) / full_height
            remapped.append({**item, "bbox": [left, top, right, bottom]})
        return remapped

    @staticmethod
    def _extract_pdf_text_items(page: fitz.Page, page_number: int) -> List[Dict[str, Any]]:
        width = float(page.rect.width)
        height = float(page.rect.height)
        items: List[Dict[str, Any]] = []
        time_candidates: List[Dict[str, Any]] = []
        words = page.get_text("words")
        merged_words = SheetMusicAnalyzer._merge_pdf_words(words)
        for x0, y0, x1, y1, word in merged_words:
            bbox = SheetMusicAnalyzer._normalize_bbox([x0, y0, x1, y1], width, height)

            if SheetMusicAnalyzer._is_time_signature(word):
                time_candidates.append(
                    {
                        "type": "time_signature",
                        "label": SheetMusicAnalyzer._normalize_time_signature(word),
                        "bbox": bbox,
                        "page": page_number,
                        "system": None,
                        "group": None,
                        "track": None,
                        "details": None,
                    }
                )
                continue

            if SheetMusicAnalyzer._is_chord(word):
                items.append(
                    {
                        "type": "chord",
                        "label": word,
                        "bbox": bbox,
                        "page": page_number,
                        "system": None,
                        "group": None,
                        "track": None,
                        "details": None,
                    }
                )

        best_time = SheetMusicAnalyzer._pick_best_time_signature(time_candidates)
        if best_time is not None:
            items.append(best_time)

        return items

    @staticmethod
    def _merge_pdf_words(words: List[Tuple]) -> List[Tuple[float, float, float, float, str]]:
        cleaned = []
        for word_info in words:
            raw_word = str(word_info[4]).strip()
            word = SheetMusicAnalyzer._clean_token(raw_word)
            if not word:
                continue
            cleaned.append((float(word_info[0]), float(word_info[1]), float(word_info[2]), float(word_info[3]), word))

        if not cleaned:
            return []

        cleaned.sort(key=lambda item: (round(item[1], 1), item[0]))
        merged: List[Tuple[float, float, float, float, str]] = []
        index = 0
        while index < len(cleaned):
            current = cleaned[index]
            best = current
            if index + 1 < len(cleaned):
                nxt = cleaned[index + 1]
                close_y = abs(current[1] - nxt[1]) <= max((current[3] - current[1]) * 0.5, 6.0)
                close_x = 0 <= (nxt[0] - current[2]) <= 18.0
                combined = f"{current[4]}{nxt[4]}"
                if close_y and close_x and SheetMusicAnalyzer._is_chord(combined):
                    best = (
                        current[0],
                        min(current[1], nxt[1]),
                        nxt[2],
                        max(current[3], nxt[3]),
                        combined,
                    )
                    index += 1
            merged.append(best)
            index += 1
        return merged

    @staticmethod
    def _extract_image_text_items(image_path: str) -> List[Dict[str, Any]]:
        from ocrmac import ocrmac

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        items: List[Dict[str, Any]] = []
        time_candidates: List[Dict[str, Any]] = []

        annotations = ocrmac.OCR(image_path).recognize()
        for text, _, bbox in annotations:
            x, y, w, h = bbox
            normalized = SheetMusicAnalyzer._normalize_bbox([x, y, x + w, y + h], width, height)
            for word in SheetMusicAnalyzer._tokenize_text_chunk(text):
                if SheetMusicAnalyzer._is_time_signature(word):
                    time_candidates.append(
                        {
                            "type": "time_signature",
                            "label": SheetMusicAnalyzer._normalize_time_signature(word),
                            "bbox": normalized,
                            "page": 1,
                            "system": None,
                            "group": None,
                            "track": None,
                            "details": None,
                        }
                    )
                    continue

                if SheetMusicAnalyzer._is_chord(word):
                    items.append(
                        {
                            "type": "chord",
                            "label": word,
                            "bbox": normalized,
                            "page": 1,
                            "system": None,
                            "group": None,
                            "track": None,
                            "details": None,
                        }
                    )

        best_time = SheetMusicAnalyzer._pick_best_time_signature(time_candidates)
        if best_time is not None:
            items.append(best_time)

        return items

    @staticmethod
    def _detect_pdf_systems(
        page: fitz.Page,
        text_items: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        chord_items = [item for item in text_items if item["type"] == "chord"]
        if chord_items:
            systems = SheetMusicAnalyzer._detect_pdf_systems_from_chords(chord_items, int(height))
            return [
                {
                    "system": index,
                    "track_count": 1,
                    "bbox": [0.0, y0, width, y1],
                }
                for index, (y0, y1) in enumerate(systems, start=1)
            ]

        lines = SheetMusicAnalyzer._extract_vertical_lines_from_page(page, width, height)
        grouped: Dict[Tuple[int, int], List[Dict[str, float]]] = defaultdict(list)
        for line in lines:
            key = (int(round(line["y0"] / 10)), int(round(line["y1"] / 10)))
            grouped[key].append(line)

        systems = []
        for index, (_, group_lines) in enumerate(sorted(grouped.items(), key=lambda item: min(line["y0"] for line in item[1])), start=1):
            y0 = min(line["y0"] for line in group_lines)
            y1 = max(line["y1"] for line in group_lines)
            systems.append({"system": index, "track_count": 1, "bbox": [0.0, y0, width, y1]})
        return systems

    @staticmethod
    def _extract_pdf_barlines(
        page: fitz.Page,
        page_number: int,
        systems: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        lines = SheetMusicAnalyzer._extract_vertical_lines_from_page(page, width, height)
        items = SheetMusicAnalyzer._build_barline_items_from_lines(lines, page_number, systems, width, height)
        min_expected = max(4, len(systems) * 2)
        if len(items) >= min_expected:
            return items

        raster_items = SheetMusicAnalyzer._extract_raster_barlines_from_pdf_page(page, page_number, systems, width, height)
        if len(raster_items) > len(items):
            return raster_items
        if raster_items:
            return SheetMusicAnalyzer._merge_barline_items(items + raster_items)
        return items

    @staticmethod
    def _build_barline_items_from_lines(
        lines: List[Dict[str, float]],
        page_number: int,
        systems: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        normalized_systems = [
            {
                "page": page_number,
                "system": system["system"],
                "track_count": system.get("track_count", 1),
                "bbox": SheetMusicAnalyzer._normalize_bbox(system["bbox"], width, height),
            }
            for system in systems
        ]
        for line in lines:
            center_y = ((line["y0"] + line["y1"]) / 2) / height
            matched = SheetMusicAnalyzer._find_system_by_y(center_y, normalized_systems)
            if matched is not None:
                system_height = max(0.001, matched["bbox"][3] - matched["bbox"][1])
                line_height = max(0.0, (line["y1"] - line["y0"]) / height)
                if line_height < max(0.07, system_height * 0.45):
                    continue
            items.append(
                {
                    "type": "barline",
                    "label": "Barline",
                    "bbox": SheetMusicAnalyzer._normalize_bbox([line["x"], line["y0"], line["x"], line["y1"]], width, height),
                    "page": page_number,
                    "system": matched["system"] if matched is not None else None,
                    "group": (matched["system"] - 1) if matched is not None else None,
                    "track": None,
                    "details": None,
                }
            )
        return items

    @staticmethod
    def _extract_raster_barlines_from_pdf_page(
        page: fitz.Page,
        page_number: int,
        systems: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        binary = SheetMusicAnalyzer._binarize_foreground(image)
        image_height, image_width = binary.shape

        lines: List[Dict[str, float]] = []
        for system in systems:
            y0, y1 = system["bbox"][1], system["bbox"][3]
            raster_y0 = max(0, min(image_height - 1, int((y0 / height) * image_height)))
            raster_y1 = max(raster_y0 + 1, min(image_height, int((y1 / height) * image_height)))
            positions = SheetMusicAnalyzer._detect_barlines_in_band(binary[raster_y0:raster_y1, :], image_width)
            for x in positions:
                lines.append(
                    {
                        "x": (x / image_width) * width,
                        "y0": y0,
                        "y1": y1,
                    }
                )
        return SheetMusicAnalyzer._build_barline_items_from_lines(lines, page_number, systems, width, height)

    @staticmethod
    def _merge_barline_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        sorted_items = sorted(items, key=lambda item: (item.get("page", 0), item.get("system") or 0, item["bbox"][0], item["bbox"][1]))
        merged = [sorted_items[0]]
        for item in sorted_items[1:]:
            current = merged[-1]
            same_page = item["page"] == current["page"]
            same_system = item.get("system") == current.get("system")
            close_x = abs(item["bbox"][0] - current["bbox"][0]) <= 0.008
            if same_page and same_system and close_x:
                current["bbox"][1] = min(current["bbox"][1], item["bbox"][1])
                current["bbox"][3] = max(current["bbox"][3], item["bbox"][3])
            else:
                merged.append(item)
        return merged

    @staticmethod
    def _extract_full_score_with_omr(image_path: str, page_number: int, skip_deskew: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        with SheetMusicAnalyzer.OMR_LOCK:
            SheetMusicAnalyzer._patch_oemer_runtime()
            oemer_ete.clear_data()
            prepared_path = SheetMusicAnalyzer._prepare_omr_source_image(image_path)
            try:
                omr_data, systems, width, height = SheetMusicAnalyzer._run_full_omr(prepared_path, skip_deskew=skip_deskew)
                items: List[Dict[str, Any]] = []
                items.extend(SheetMusicAnalyzer._serialize_omr_barlines(omr_data["barlines"], page_number, width, height))
                items.extend(SheetMusicAnalyzer._serialize_omr_clefs(omr_data["clefs"], page_number, width, height))
                items.extend(SheetMusicAnalyzer._serialize_omr_sfns(omr_data["sfns"], page_number, width, height))
                items.extend(SheetMusicAnalyzer._serialize_omr_rests(omr_data["rests"], page_number, width, height))
                items.extend(SheetMusicAnalyzer._serialize_omr_notes(omr_data["notes"], page_number, width, height))
                normalized_systems = [
                    {
                        "page": page_number,
                        "system": system["system"],
                        "track_count": system["track_count"],
                        "bbox": SheetMusicAnalyzer._normalize_bbox(system["bbox"], width, height),
                    }
                    for system in systems
                ]
                return items, normalized_systems
            finally:
                if os.path.exists(prepared_path):
                    os.remove(prepared_path)
                oemer_ete.clear_data()

    @staticmethod
    def _prepare_omr_source_image(image_path: str) -> str:
        with Image.open(image_path) as source:
            prepared = SheetMusicAnalyzer._normalize_omr_image(source)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            prepared.save(handle.name)
            return handle.name

    @staticmethod
    def _normalize_omr_image(source: Image.Image) -> Image.Image:
        rgba = source.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composed = Image.alpha_composite(canvas, rgba).convert("L")

        grayscale = np.array(composed, dtype=np.uint8)
        if float(np.median(grayscale)) < 96:
            grayscale = 255 - grayscale

        grayscale = cv2.normalize(grayscale, None, 0, 255, cv2.NORM_MINMAX)
        enhanced = ImageOps.autocontrast(Image.fromarray(grayscale), cutoff=1)
        enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1.5, percent=175, threshold=2))

        normalized = np.array(enhanced, dtype=np.uint8)
        binary = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
        blended = cv2.addWeighted(normalized, 0.55, binary, 0.45, 0)

        height, width = blended.shape
        min_side = min(height, width)
        if min_side < 1200:
            scale = 1200 / float(min_side)
            blended = cv2.resize(
                blended,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )

        return Image.fromarray(blended).convert("RGB")

    @staticmethod
    def _extract_vertical_lines_from_page(page: fitz.Page, width: float, height: float) -> List[Dict[str, float]]:
        try:
            drawings = page.get_drawings()
        except Exception:
            return []

        lines: List[Dict[str, float]] = []
        for drawing in drawings:
            for item in drawing.get("items", []):
                op = item[0]
                if op == "l":
                    p1, p2 = item[1], item[2]
                    x0, y0 = float(p1.x), float(p1.y)
                    x1, y1 = float(p2.x), float(p2.y)
                    if abs(x0 - x1) <= max(width * 0.0025, 1.4) and abs(y1 - y0) >= max(height * 0.03, 18):
                        lines.append({
                            "x": (x0 + x1) / 2,
                            "y0": min(y0, y1),
                            "y1": max(y0, y1),
                            "height": abs(y1 - y0),
                        })
                elif op == "re":
                    rect = item[1]
                    rect_width = float(rect.width)
                    rect_height = float(rect.height)
                    if rect_width <= max(width * 0.004, 2.0) and rect_height >= max(height * 0.03, 18):
                        lines.append({
                            "x": float(rect.x0 + rect.x1) / 2,
                            "y0": float(rect.y0),
                            "y1": float(rect.y1),
                            "height": rect_height,
                        })
        return SheetMusicAnalyzer._merge_vertical_lines(lines, width)

    @staticmethod
    def _merge_vertical_lines(lines: List[Dict[str, float]], width: float) -> List[Dict[str, float]]:
        if not lines:
            return []
        sorted_lines = sorted(lines, key=lambda item: (item["y0"], item["x"]))
        merged = [sorted_lines[0].copy()]
        tolerance = max(width * 0.003, 2.0)

        for line in sorted_lines[1:]:
            current = merged[-1]
            same_column = abs(line["x"] - current["x"]) <= tolerance
            overlapping_y = line["y0"] <= current["y1"] + 6 and line["y1"] >= current["y0"] - 6
            if same_column and overlapping_y:
                current["x"] = (current["x"] + line["x"]) / 2
                current["y0"] = min(current["y0"], line["y0"])
                current["y1"] = max(current["y1"], line["y1"])
                current["height"] = current["y1"] - current["y0"]
            else:
                merged.append(line.copy())
        return merged

    @staticmethod
    def _detect_systems_from_chords(chords: List[Dict[str, Any]], height: int) -> List[Tuple[int, int]]:
        ordered = sorted(
            [
                (
                    int(((item["bbox"][1] + item["bbox"][3]) / 2) * height),
                    int((item["bbox"][3] - item["bbox"][1]) * height),
                    int(item["bbox"][1] * height),
                    int(item["bbox"][3] * height),
                )
                for item in chords
            ],
            key=lambda item: item[0],
        )
        if not ordered:
            return []

        heights = [max(12, item[1]) for item in ordered]
        gap_threshold = max(int(np.median(heights) * 2.2), 38)
        padding = max(int(np.median(heights) * 1.8), 24)

        groups = [[ordered[0]]]
        for item in ordered[1:]:
            if item[0] - groups[-1][-1][0] <= gap_threshold:
                groups[-1].append(item)
            else:
                groups.append([item])

        systems: List[Tuple[int, int]] = []
        for group in groups:
            y0 = max(0, min(item[2] for item in group) - padding)
            y1 = min(height, max(item[3] for item in group) + padding)
            if systems and y0 <= systems[-1][1]:
                systems[-1] = (systems[-1][0], max(systems[-1][1], y1))
            else:
                systems.append((y0, y1))
        return systems

    @staticmethod
    def _detect_pdf_systems_from_chords(chords: List[Dict[str, Any]], height: int) -> List[Tuple[int, int]]:
        ordered = sorted(
            [
                (
                    int(((item["bbox"][1] + item["bbox"][3]) / 2) * height),
                    int(item["bbox"][1] * height),
                    int(item["bbox"][3] * height),
                )
                for item in chords
            ],
            key=lambda item: item[0],
        )
        if not ordered:
            return []

        groups = [[ordered[0]]]
        gap_threshold = 44
        for item in ordered[1:]:
            if item[0] - groups[-1][-1][0] <= gap_threshold:
                groups[-1].append(item)
            else:
                groups.append([item])

        systems: List[Tuple[int, int]] = []
        top_padding = max(72, height // 14)
        bottom_padding = max(96, height // 11)
        for index, group in enumerate(groups):
            group_top = min(item[1] for item in group)
            group_bottom = max(item[2] for item in group)
            y0 = max(0, group_top - top_padding)
            y1 = min(height, group_bottom + bottom_padding)

            if index + 1 < len(groups):
                next_top = min(item[1] for item in groups[index + 1])
                midpoint = int((group_bottom + next_top) / 2)
                y1 = min(y1, max(group_bottom + 24, midpoint))

            if systems and y0 <= systems[-1][1]:
                previous_y0, previous_y1 = systems[-1]
                cutoff = max(previous_y0 + 24, int((previous_y1 + y0) / 2))
                systems[-1] = (previous_y0, cutoff)
                y0 = min(height - 1, cutoff + 1)

            if y1 - y0 >= 36:
                systems.append((y0, y1))

        return systems

    @staticmethod
    def _binarize_foreground(image: Image.Image) -> np.ndarray:
        gray = np.array(image.convert("L"), dtype=np.uint8)
        if float(gray.mean()) >= 127:
            threshold = int(np.percentile(gray, 42))
            return gray <= threshold
        threshold = int(np.percentile(gray, 68))
        return gray >= threshold

    @staticmethod
    def _detect_barlines_in_band(band_binary: np.ndarray, page_width: int) -> List[int]:
        band_height, band_width = band_binary.shape
        continuity = np.zeros(band_width, dtype=int)
        coverage = np.zeros(band_width, dtype=int)

        for x in range(band_width):
            column = band_binary[:, x]
            coverage[x] = int(column.sum())
            run = 0
            best = 0
            for value in column:
                if value:
                    run += 1
                    best = max(best, run)
                else:
                    run = 0
            continuity[x] = best

        run_threshold = max(int(band_height * 0.16), 8)
        coverage_threshold = max(int(band_height * 0.58), 18)
        candidate_cols = np.where((continuity >= run_threshold) & (coverage >= coverage_threshold))[0].tolist()
        if not candidate_cols:
            return []

        groups = [[candidate_cols[0]]]
        for col in candidate_cols[1:]:
            if col - groups[-1][-1] <= 2:
                groups[-1].append(col)
            else:
                groups.append([col])

        positions: List[int] = []
        max_width = max(12, int(page_width * 0.016))
        for group in groups:
            if not group:
                continue
            group_width = group[-1] - group[0] + 1
            if group_width > max_width:
                continue
            positions.append(int((group[0] + group[-1]) / 2))
        return positions

    @staticmethod
    def _run_full_omr(image_path: str, skip_deskew: bool = False) -> Tuple[Dict[str, List[Any]], List[Dict[str, Any]], int, int]:
        staff, symbols, stems_rests, notehead, clefs_keys = oemer_ete.generate_pred(image_path, use_tf=False)

        image = cv2.imread(image_path)
        image = cv2.resize(image, (staff.shape[1], staff.shape[0]))

        if not skip_deskew:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    coords_x, coords_y = estimate_coords(staff)
                if not np.isfinite(coords_x).all() or not np.isfinite(coords_y).all():
                    raise ValueError("Non-finite dewarp coordinates")

                staff = dewarp(staff, coords_x, coords_y)
                symbols = dewarp(symbols, coords_x, coords_y)
                stems_rests = dewarp(stems_rests, coords_x, coords_y)
                notehead = dewarp(notehead, coords_x, coords_y)
                clefs_keys = dewarp(clefs_keys, coords_x, coords_y)
                for channel in range(image.shape[2]):
                    image[..., channel] = dewarp(image[..., channel], coords_x, coords_y)
            except Exception:
                # Some PDF pages fail to produce stable deskew coordinates.
                # In that case continue with the raw predictions instead of dropping the page.
                pass

        combined_symbols = symbols + stems_rests + clefs_keys
        combined_symbols[combined_symbols > 1] = 1

        oemer_layers.register_layer("stems_rests_pred", stems_rests)
        oemer_layers.register_layer("clefs_keys_pred", clefs_keys)
        oemer_layers.register_layer("notehead_pred", notehead)
        oemer_layers.register_layer("symbols_pred", combined_symbols)
        oemer_layers.register_layer("staff_pred", staff)
        oemer_layers.register_layer("original_image", image)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            staffs, zones = staff_extract()
        oemer_layers.register_layer("staffs", staffs)
        oemer_layers.register_layer("zones", zones)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            notes = note_extract()
        oemer_layers.register_layer("notes", np.array(notes))
        oemer_layers.register_layer("note_id", np.zeros(combined_symbols.shape, dtype=int) - 1)
        oemer_ete.register_note_id()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            groups, group_map = group_extract()
        oemer_layers.register_layer("note_groups", np.array(groups))
        oemer_layers.register_layer("group_map", group_map)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            barlines, clefs, sfns, rests = symbol_extract()
        oemer_layers.register_layer("barlines", np.array(barlines))
        oemer_layers.register_layer("clefs", np.array(clefs))
        oemer_layers.register_layer("sfns", np.array(sfns))
        oemer_layers.register_layer("rests", np.array(rests))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rhythm_extract()

        notes = np.asarray(oemer_layers.get_layer("notes"), dtype=object).reshape(-1).tolist()
        systems = SheetMusicAnalyzer._collect_systems(np.asarray(staffs, dtype=object).reshape(-1).tolist())
        if not systems:
            systems = SheetMusicAnalyzer._infer_systems_from_omr_items(
                [*notes, *list(barlines), *list(clefs), *list(sfns), *list(rests)]
            )

        return {
            "barlines": list(barlines),
            "clefs": list(clefs),
            "sfns": list(sfns),
            "rests": list(rests),
            "notes": notes,
        }, systems, int(image.shape[1]), int(image.shape[0])

    @staticmethod
    def _serialize_omr_barlines(barlines: List[Any], page_number: int, width: int, height: int) -> List[Dict[str, Any]]:
        items = []
        for barline in barlines:
            items.append(
                {
                    "type": "barline",
                    "label": "Barline",
                    "bbox": SheetMusicAnalyzer._normalize_bbox(barline.bbox, width, height),
                    "page": page_number,
                    "system": int(barline.group) + 1 if getattr(barline, "group", None) is not None else None,
                    "group": int(barline.group) if getattr(barline, "group", None) is not None else None,
                    "track": None,
                    "details": None,
                }
            )
        return items

    @staticmethod
    def _serialize_omr_clefs(clefs: List[Any], page_number: int, width: int, height: int) -> List[Dict[str, Any]]:
        items = []
        for clef in clefs:
            items.append(
                {
                    "type": "clef",
                    "label": SheetMusicAnalyzer._enum_name(getattr(clef, "label", None)),
                    "bbox": SheetMusicAnalyzer._normalize_bbox(clef.bbox, width, height),
                    "page": page_number,
                    "system": int(clef.group) + 1 if getattr(clef, "group", None) is not None else None,
                    "group": int(clef.group) if getattr(clef, "group", None) is not None else None,
                    "track": getattr(clef, "track", None),
                    "details": None,
                }
            )
        return items

    @staticmethod
    def _serialize_omr_sfns(sfns: List[Any], page_number: int, width: int, height: int) -> List[Dict[str, Any]]:
        items = []
        for sfn in sfns:
            details = SheetMusicAnalyzer._stringify_details(
                note_id=getattr(sfn, "note_id", None),
                is_key=getattr(sfn, "is_key", None),
            )
            items.append(
                {
                    "type": "key_signature" if getattr(sfn, "is_key", False) else "accidental",
                    "label": SheetMusicAnalyzer._enum_name(getattr(sfn, "label", None)),
                    "bbox": SheetMusicAnalyzer._normalize_bbox(sfn.bbox, width, height),
                    "page": page_number,
                    "system": int(sfn.group) + 1 if getattr(sfn, "group", None) is not None else None,
                    "group": int(sfn.group) if getattr(sfn, "group", None) is not None else None,
                    "track": getattr(sfn, "track", None),
                    "details": details or None,
                }
            )
        return items

    @staticmethod
    def _serialize_omr_rests(rests: List[Any], page_number: int, width: int, height: int) -> List[Dict[str, Any]]:
        items = []
        for rest in rests:
            details = SheetMusicAnalyzer._stringify_details(has_dot=getattr(rest, "has_dot", None))
            items.append(
                {
                    "type": "rest",
                    "label": SheetMusicAnalyzer._enum_name(getattr(rest, "label", None)),
                    "bbox": SheetMusicAnalyzer._normalize_bbox(rest.bbox, width, height),
                    "page": page_number,
                    "system": int(rest.group) + 1 if getattr(rest, "group", None) is not None else None,
                    "group": int(rest.group) if getattr(rest, "group", None) is not None else None,
                    "track": getattr(rest, "track", None),
                    "details": details or None,
                }
            )
        return items

    @staticmethod
    def _serialize_omr_notes(notes: List[Any], page_number: int, width: int, height: int) -> List[Dict[str, Any]]:
        items = []
        for note in notes:
            if getattr(note, "invalid", False) or getattr(note, "bbox", None) is None:
                continue
            details = SheetMusicAnalyzer._stringify_details(
                pitch=getattr(note, "pitch", None),
                has_dot=getattr(note, "has_dot", None),
                stem_up=getattr(note, "stem_up", None),
                stem_right=getattr(note, "stem_right", None),
                staff_line_pos=getattr(note, "staff_line_pos", None),
                note_group_id=getattr(note, "note_group_id", None),
                accidental=SheetMusicAnalyzer._enum_name(getattr(note, "sfn", None)),
            )
            items.append(
                {
                    "type": "note",
                    "label": SheetMusicAnalyzer._enum_name(getattr(note, "label", None)),
                    "bbox": SheetMusicAnalyzer._normalize_bbox(note.bbox, width, height),
                    "page": page_number,
                    "system": int(note.group) + 1 if getattr(note, "group", None) is not None else None,
                    "group": int(note.group) if getattr(note, "group", None) is not None else None,
                    "track": getattr(note, "track", None),
                    "details": details or None,
                }
            )
        return items

    @staticmethod
    def _stringify_details(**kwargs: Any) -> Dict[str, str]:
        details = {}
        for key, value in kwargs.items():
            if value is None:
                continue
            details[key] = str(value)
        return details

    @staticmethod
    def _enum_name(value: Any) -> str:
        if value is None:
            return "Unknown"
        return getattr(value, "name", str(value))

    @staticmethod
    def _patch_oemer_runtime() -> None:
        oemer_ete.inference = SheetMusicAnalyzer._cpu_inference
        oemer_inference.inference = SheetMusicAnalyzer._cpu_inference

    @staticmethod
    def _cpu_inference(
        model_path: str,
        img_path: str,
        step_size: int = 128,
        batch_size: int = 16,
        manual_th=None,
        use_tf: bool = False,
    ):
        onnx_path = os.path.join(model_path, "model.onnx")
        with open(os.path.join(model_path, "metadata.pkl"), "rb") as handle:
            metadata = pickle.load(handle)
        session = rt.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        output_names = metadata["output_names"]
        input_shape = metadata["input_shape"]
        output_shape = metadata["output_shape"]

        image = cv2.imread(img_path)
        image = Image.fromarray(image).convert("RGB")
        image = np.array(resize_image(image))
        win_size = input_shape[1]
        data = []

        for y in range(0, image.shape[0], step_size):
            if y + win_size > image.shape[0]:
                y = image.shape[0] - win_size
            for x in range(0, image.shape[1], step_size):
                if x + win_size > image.shape[1]:
                    x = image.shape[1] - win_size
                data.append(image[y:y + win_size, x:x + win_size])

        predictions = []
        for idx in range(0, len(data), batch_size):
            batch = np.array(data[idx:idx + batch_size])
            predictions.append(session.run(output_names, {"input": batch})[0])

        merged_shape = image.shape[:2] + (output_shape[-1],)
        out = np.zeros(merged_shape, dtype=np.float32)
        mask = np.zeros(merged_shape, dtype=np.float32)
        hop_index = 0

        for y in range(0, image.shape[0], step_size):
            if y + win_size > image.shape[0]:
                y = image.shape[0] - win_size
            for x in range(0, image.shape[1], step_size):
                if x + win_size > image.shape[1]:
                    x = image.shape[1] - win_size
                batch_index = hop_index // batch_size
                remainder = hop_index % batch_size
                hop = predictions[batch_index][remainder]
                out[y:y + win_size, x:x + win_size] += hop
                mask[y:y + win_size, x:x + win_size] += 1
                hop_index += 1

        out /= mask
        if manual_th is None:
            class_map = np.argmax(out, axis=-1)
        else:
            class_map = np.zeros(out.shape[:2] + (len(manual_th),))
            for idx, threshold in enumerate(manual_th):
                class_map[..., idx] = np.where(out[..., idx + 1] > threshold, 1, 0)
        return class_map, out

    @staticmethod
    def _collect_systems(staffs: Iterable[Any]) -> List[Dict[str, Any]]:
        grouped: Dict[int, List[Any]] = defaultdict(list)
        for staff in staffs:
            grouped[int(getattr(staff, "group", 0))].append(staff)

        systems: List[Dict[str, Any]] = []
        for group, group_staffs in sorted(grouped.items()):
            x0 = min(float(staff.x_left) for staff in group_staffs)
            y0 = min(float(staff.y_upper) for staff in group_staffs)
            x1 = max(float(staff.x_right) for staff in group_staffs)
            y1 = max(float(staff.y_lower) for staff in group_staffs)
            systems.append(
                {
                    "system": group + 1,
                    "track_count": len(group_staffs),
                    "bbox": [x0, y0, x1, y1],
                }
            )
        return systems

    @staticmethod
    def _infer_systems_from_omr_items(items: Iterable[Any]) -> List[Dict[str, Any]]:
        grouped: Dict[int, List[Any]] = defaultdict(list)
        for item in items:
            bbox = getattr(item, "bbox", None)
            if bbox is None:
                continue
            group = int(getattr(item, "group", 0) or 0)
            grouped[group].append(item)

        systems: List[Dict[str, Any]] = []
        for group, group_items in sorted(grouped.items()):
            if not group_items:
                continue
            x0 = min(float(item.bbox[0]) for item in group_items)
            y0 = min(float(item.bbox[1]) for item in group_items)
            x1 = max(float(item.bbox[2]) for item in group_items)
            y1 = max(float(item.bbox[3]) for item in group_items)
            track_count = len({
                int(track)
                for track in (getattr(item, "track", None) for item in group_items)
                if track is not None
            }) or 1
            systems.append(
                {
                    "system": group + 1,
                    "track_count": track_count,
                    "bbox": [x0, y0, x1, y1],
                }
            )
        return systems

    @staticmethod
    def _assign_items_to_systems(items: List[Dict[str, Any]], systems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for item in items:
            if item["type"] == "barline":
                continue
            center_y = (item["bbox"][1] + item["bbox"][3]) / 2
            system = SheetMusicAnalyzer._find_system_by_y(center_y, systems)
            if system is not None:
                item["system"] = system["system"]
                item["group"] = system["system"] - 1

        items.sort(
            key=lambda item: (
                item["page"],
                item.get("system") or 0,
                item["bbox"][1],
                item["bbox"][0],
                SheetMusicAnalyzer.TYPE_PRIORITY.get(item["type"], 99),
            )
        )
        return items

    @staticmethod
    def _find_system_by_y(center_y: float, systems: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not systems:
            return None

        containing = [system for system in systems if system["bbox"][1] <= center_y <= system["bbox"][3]]
        if containing:
            return min(containing, key=lambda system: abs(((system["bbox"][1] + system["bbox"][3]) / 2) - center_y))
        return min(systems, key=lambda system: abs(((system["bbox"][1] + system["bbox"][3]) / 2) - center_y))

    @staticmethod
    def _normalize_bbox(bbox: Iterable[float], width: float, height: float) -> List[float]:
        x0, y0, x1, y1 = [float(value) for value in bbox]
        normalized = [
            max(0.0, min(1.0, x0 / width)),
            max(0.0, min(1.0, y0 / height)),
            max(0.0, min(1.0, x1 / width)),
            max(0.0, min(1.0, y1 / height)),
        ]
        if normalized[2] < normalized[0]:
            normalized[0], normalized[2] = normalized[2], normalized[0]
        if normalized[3] < normalized[1]:
            normalized[1], normalized[3] = normalized[3], normalized[1]
        return normalized

    @staticmethod
    def _is_chord(word: str) -> bool:
        return bool(word) and word not in SheetMusicAnalyzer.NON_CHORD_MARKINGS and bool(SheetMusicAnalyzer.CHORD_PATTERN.match(word))

    @staticmethod
    def _is_time_signature(word: str) -> bool:
        return bool(SheetMusicAnalyzer.TS_PATTERN.match(word) or SheetMusicAnalyzer.C_TIME_PATTERN.match(word))

    @staticmethod
    def _normalize_time_signature(word: str) -> str:
        return "4/4 (C)" if SheetMusicAnalyzer.C_TIME_PATTERN.match(word) else word

    @staticmethod
    def _pick_best_time_signature(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not candidates:
            return None

        preferred = [
            item for item in candidates
            if item["bbox"][0] <= 0.45 and item["bbox"][1] <= 0.7
        ]
        pool = preferred or candidates
        return min(pool, key=lambda item: (item["bbox"][0] + item["bbox"][1], item["bbox"][1], item["bbox"][0]))

    @staticmethod
    def _tokenize_text_chunk(text: str) -> List[str]:
        tokens = []
        for raw in re.split(r"\s+", text.strip()):
            word = SheetMusicAnalyzer._clean_token(raw)
            if word:
                tokens.append(word)
        return tokens

    @staticmethod
    def _clean_token(word: str) -> str:
        return word.strip().strip(".,;:|[]{}<>")

    @staticmethod
    def _build_measures(items: List[Dict[str, Any]], systems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        measures: List[Dict[str, Any]] = []
        grouped_systems: Dict[Tuple[int, int], Dict[str, Any]] = {
            (system["page"], system["system"]): system for system in systems
        }

        for (page, system_no), system in sorted(grouped_systems.items()):
            system_items = [item for item in items if item["page"] == page and item.get("system") == system_no]
            chords = [item for item in system_items if item["type"] == "chord"]
            barlines = [item for item in system_items if item["type"] == "barline"]
            time_signatures = [item for item in system_items if item["type"] == "time_signature"]

            if not chords and not barlines:
                continue

            normalized_boundaries = SheetMusicAnalyzer._derive_measure_boundaries(system, barlines, chords)
            if len(normalized_boundaries) < 2:
                continue

            measure_index = 1
            for left, right in zip(normalized_boundaries, normalized_boundaries[1:]):
                if right - left < 0.035:
                    continue
                measure_chords = [
                    chord["label"]
                    for chord in chords
                    if left <= ((chord["bbox"][0] + chord["bbox"][2]) / 2) <= right
                ]
                measures.append(
                    {
                        "page": page,
                        "system": system_no,
                        "index": measure_index,
                        "bbox": [left, system["bbox"][1], right, system["bbox"][3]],
                        "chords": measure_chords,
                        "time_signature": time_signatures[0]["label"] if time_signatures else None,
                    }
                )
                measure_index += 1

        return measures

    @staticmethod
    def _derive_measure_boundaries(
        system: Dict[str, Any],
        barlines: List[Dict[str, Any]],
        chords: List[Dict[str, Any]],
    ) -> List[float]:
        system_left = float(system["bbox"][0])
        system_right = float(system["bbox"][2])
        bar_positions = sorted({
            round((item["bbox"][0] + item["bbox"][2]) / 2, 4)
            for item in barlines
            if system_left <= ((item["bbox"][0] + item["bbox"][2]) / 2) <= system_right
        })
        chord_centers = sorted((item["bbox"][0] + item["bbox"][2]) / 2 for item in chords)

        left_edge = system_left
        right_edge = system_right
        if chord_centers:
            left_edge = max(system_left, min(chord_centers) - 0.08)
            right_edge = min(system_right, max(chord_centers) + 0.08)
        if bar_positions:
            left_edge = max(system_left, min(left_edge, bar_positions[0]))
            right_edge = min(system_right, max(right_edge, bar_positions[-1]))

        if len(bar_positions) >= 3:
            return SheetMusicAnalyzer._normalize_boundaries([left_edge, *bar_positions, right_edge], left_edge, right_edge)

        if chord_centers:
            groups = SheetMusicAnalyzer._group_chords_for_measures(chord_centers)
            boundaries = [left_edge]
            for current, nxt in zip(groups, groups[1:]):
                boundaries.append((current[-1] + nxt[0]) / 2)
            boundaries.append(right_edge)
            return SheetMusicAnalyzer._normalize_boundaries(boundaries, left_edge, right_edge)

        return SheetMusicAnalyzer._normalize_boundaries([left_edge, right_edge], left_edge, right_edge)

    @staticmethod
    def _group_chords_for_measures(chord_centers: List[float]) -> List[List[float]]:
        if not chord_centers:
            return []
        if len(chord_centers) == 1:
            return [[chord_centers[0]]]

        gaps = [right - left for left, right in zip(chord_centers, chord_centers[1:])]
        median_gap = float(np.median(gaps))
        merge_threshold = max(0.065, min(0.14, median_gap * 0.58))

        groups = [[chord_centers[0]]]
        for center in chord_centers[1:]:
            if center - groups[-1][-1] <= merge_threshold:
                groups[-1].append(center)
            else:
                groups.append([center])
        return groups

    @staticmethod
    def _normalize_boundaries(boundaries: List[float], left_edge: float, right_edge: float) -> List[float]:
        ordered = []
        for boundary in sorted(boundaries):
            clamped = max(left_edge, min(right_edge, boundary))
            if not ordered or clamped - ordered[-1] > 0.02:
                ordered.append(clamped)
        if len(ordered) < 2:
            return [left_edge, right_edge]
        ordered[0] = left_edge
        ordered[-1] = right_edge
        return ordered

    @staticmethod
    def _build_summary_metadata(items: List[Dict[str, Any]], systems: List[Dict[str, Any]], engine: str) -> Dict[str, str]:
        counter = Counter(item["type"] for item in items)
        pages = sorted({item["page"] for item in items} | {system["page"] for system in systems})
        time_signature = next((item["label"] for item in items if item["type"] == "time_signature"), "Unknown")
        return {
            "engine": engine,
            "pages": str(max(len(pages), 1)),
            "systems": str(len(systems)),
            "notes": str(counter.get("note", 0)),
            "rests": str(counter.get("rest", 0)),
            "clefs": str(counter.get("clef", 0)),
            "accidentals": str(counter.get("accidental", 0)),
            "key_signatures": str(counter.get("key_signature", 0)),
            "barlines": str(counter.get("barline", 0)),
            "chords": str(counter.get("chord", 0)),
            "time_signature": time_signature,
        }

    @staticmethod
    def humanize_metadata_key(key: str) -> str:
        return SheetMusicAnalyzer.META_LABELS.get(key, key.replace("_", " ").title())
