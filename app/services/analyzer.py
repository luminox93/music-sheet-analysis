import re
from io import BytesIO
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import fitz
import numpy as np
from PIL import Image


class SheetMusicAnalyzer:
    VERTICAL_LINE_COLOR_MAP = {
        "short-thin": ("#64748b", "rgba(100, 116, 139, 0.24)"),
        "short-medium": ("#2563eb", "rgba(37, 99, 235, 0.22)"),
        "short-thick": ("#7c3aed", "rgba(124, 58, 237, 0.22)"),
        "medium-thin": ("#0891b2", "rgba(8, 145, 178, 0.22)"),
        "medium-medium": ("#0f766e", "rgba(15, 118, 110, 0.22)"),
        "medium-thick": ("#4f46e5", "rgba(79, 70, 229, 0.22)"),
        "long-thin": ("#ca8a04", "rgba(202, 138, 4, 0.22)"),
        "long-medium": ("#ea580c", "rgba(234, 88, 12, 0.22)"),
        "long-thick": ("#dc2626", "rgba(220, 38, 38, 0.22)"),
    }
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
    @staticmethod
    def extract_text_from_pdf(pdf_bytes: bytes):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            for page_index, page in enumerate(doc):
                page_number = page_index + 1
                page_items, page_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, page_number)
                items.extend(page_items)
                systems.extend(page_systems)
        finally:
            doc.close()

        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="PDF Vector + Text")
        return items, metadata, systems, measures

    @staticmethod
    def extract_omr_from_pdf(pdf_bytes: bytes):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            for page_index, page in enumerate(doc):
                page_number = page_index + 1
                try:
                    page_items, page_systems = SheetMusicAnalyzer._extract_pdf_page_items(page, page_number)
                except Exception:
                    continue
                items.extend(page_items)
                systems.extend(page_systems)
        finally:
            doc.close()

        measures = SheetMusicAnalyzer._build_measures(items, systems)
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="PDF Vector + Text")
        return items, metadata, systems, measures

    @staticmethod
    def extract_preview_from_pdf(pdf_bytes: bytes):
        items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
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
    def extract_text_from_image(image_bytes: bytes):
        return SheetMusicAnalyzer.extract_preview_from_image(image_bytes)

    @staticmethod
    def extract_omr_from_image(image_bytes: bytes):
        return SheetMusicAnalyzer.extract_preview_from_image(image_bytes)

    @staticmethod
    def extract_preview_from_image(image_bytes: bytes):
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size

        text_items = SheetMusicAnalyzer._extract_image_text_items(image_bytes)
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
        metadata = SheetMusicAnalyzer._build_summary_metadata(items, systems, engine="Image OCR")
        return items, metadata, systems, measures

    @staticmethod
    def _extract_pdf_page_items(page: fitz.Page, page_number: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        text_items: List[Dict[str, Any]] = []
        vector_items: List[Dict[str, Any]] = []
        systems: List[Dict[str, Any]] = []
        text_error: Optional[Exception] = None
        vector_error: Optional[Exception] = None

        try:
            text_items = SheetMusicAnalyzer._extract_pdf_text_items(page, page_number)
        except Exception as exc:
            text_error = exc

        try:
            vector_items, systems = SheetMusicAnalyzer._extract_full_score_from_pdf_page(page, page_number)
        except Exception as exc:
            vector_error = exc

        if systems:
            items = SheetMusicAnalyzer._assign_items_to_systems(text_items + vector_items, systems)
            return items, systems

        if text_items:
            text_only_items, text_only_systems = SheetMusicAnalyzer._extract_pdf_page_text_only(page, page_number, text_items=text_items)
            if vector_items:
                combined_items = SheetMusicAnalyzer._assign_items_to_systems(text_only_items + vector_items, text_only_systems)
                return combined_items, text_only_systems
            return text_only_items, text_only_systems

        if vector_items:
            return vector_items, []

        if text_error is not None:
            raise text_error
        if vector_error is not None:
            raise vector_error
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
        width = float(page.rect.width)
        height = float(page.rect.height)
        raw_systems = SheetMusicAnalyzer._extract_pdf_staff_systems(page, width, height)
        systems = [
            {
                "page": page_number,
                "system": system["system"],
                "track_count": 1,
                "bbox": SheetMusicAnalyzer._normalize_bbox(system["bbox"], width, height),
            }
            for system in raw_systems
        ]
        items = SheetMusicAnalyzer._extract_pdf_vertical_line_items(page, page_number, raw_systems, width, height)
        items.extend(SheetMusicAnalyzer._extract_pdf_barlines(page, page_number, raw_systems, width, height))
        return items, systems

    @staticmethod
    def _extract_pdf_vertical_line_items(
        page: fitz.Page,
        page_number: int,
        systems: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        lines = SheetMusicAnalyzer._extract_vertical_lines_from_page(page, width, height, systems)
        items: List[Dict[str, Any]] = []
        for line in lines:
            matched_system = None
            for system in systems:
                if system["bbox"][1] <= line["y1"] and system["bbox"][3] >= line["y0"]:
                    matched_system = system
                    break
            details = SheetMusicAnalyzer._describe_vertical_line(line)
            half_width = max(line["thickness"] / 2.0, 0.8)

            items.append(
                {
                    "type": "vertical_line",
                    "label": "VerticalLine",
                    "bbox": SheetMusicAnalyzer._normalize_bbox([line["x"] - half_width, line["y0"], line["x"] + half_width, line["y1"]], width, height),
                    "page": page_number,
                    "system": matched_system["system"] if matched_system is not None else None,
                    "group": (matched_system["system"] - 1) if matched_system is not None else None,
                    "track": None,
                    "details": details,
                }
            )
        return items

    @staticmethod
    def _describe_vertical_line(line: Dict[str, float]) -> Dict[str, str]:
        length_bucket = SheetMusicAnalyzer._bucket_vertical_line_length(line["height"])
        thickness_bucket = SheetMusicAnalyzer._bucket_vertical_line_thickness(line["thickness"])
        profile = f"{length_bucket}-{thickness_bucket}"
        stroke_color, fill_color = SheetMusicAnalyzer.VERTICAL_LINE_COLOR_MAP.get(
            profile,
            ("#475569", "rgba(71, 85, 105, 0.2)"),
        )
        return {
            "source": "pdf_vector",
            "color": stroke_color,
            "stroke_color": stroke_color,
            "fill_color": fill_color,
            "profile": profile,
            "length_bucket": length_bucket,
            "thickness_bucket": thickness_bucket,
            "length": f"{line['height']:.2f}",
            "thickness": f"{line['thickness']:.2f}",
        }

    @staticmethod
    def _bucket_vertical_line_length(length: float) -> str:
        if length >= 110:
            return "long"
        if length >= 48:
            return "medium"
        return "short"

    @staticmethod
    def _bucket_vertical_line_thickness(thickness: float) -> str:
        if thickness >= 2.4:
            return "thick"
        if thickness >= 1.25:
            return "medium"
        return "thin"

    @staticmethod
    def _extract_horizontal_lines_from_page(page: fitz.Page, width: float, height: float) -> List[Dict[str, float]]:
        try:
            drawings = page.get_drawings()
        except Exception:
            return []

        min_length = max(width * 0.12, 36.0)
        tolerance = max(height * 0.0012, 1.0)
        lines: List[Dict[str, float]] = []
        for drawing in drawings:
            line_width = float(drawing.get("width") or 1.0)
            for item in drawing.get("items", []):
                op = item[0]
                if op == "l":
                    p1, p2 = item[1], item[2]
                    x0, y0 = float(p1.x), float(p1.y)
                    x1, y1 = float(p2.x), float(p2.y)
                    if abs(y0 - y1) <= tolerance and abs(x1 - x0) >= min_length:
                        lines.append(
                            {
                                "x0": min(x0, x1),
                                "x1": max(x0, x1),
                                "y": (y0 + y1) / 2,
                                "linewidth": line_width,
                            }
                        )
                elif op == "re":
                    rect = item[1]
                    rect_width = float(rect.width)
                    rect_height = float(rect.height)
                    if rect_width >= min_length and rect_height <= max(tolerance * 1.5, 2.0):
                        lines.append(
                            {
                                "x0": float(rect.x0),
                                "x1": float(rect.x1),
                                "y": float(rect.y0 + rect.y1) / 2,
                                "linewidth": max(line_width, rect_height),
                            }
                        )

        if not lines:
            return []

        lines.sort(key=lambda line: (line["y"], line["x0"]))
        merged: List[Dict[str, float]] = [lines[0].copy()]
        for line in lines[1:]:
            current = merged[-1]
            y_close = abs(line["y"] - current["y"]) <= tolerance
            x_overlap = max(0.0, min(line["x1"], current["x1"]) - max(line["x0"], current["x0"]))
            min_width = max(1.0, min(line["x1"] - line["x0"], current["x1"] - current["x0"]))
            if y_close and x_overlap / min_width >= 0.6:
                current["x0"] = min(current["x0"], line["x0"])
                current["x1"] = max(current["x1"], line["x1"])
                current["y"] = (current["y"] + line["y"]) / 2
                current["linewidth"] = max(current["linewidth"], line["linewidth"])
            else:
                merged.append(line.copy())
        return merged

    @staticmethod
    def _extract_pdf_staff_systems(page: fitz.Page, width: float, height: float) -> List[Dict[str, Any]]:
        lines = SheetMusicAnalyzer._extract_horizontal_lines_from_page(page, width, height)
        if len(lines) < 5:
            return []

        staffs: List[Dict[str, Any]] = []
        idx = 0
        while idx <= len(lines) - 5:
            cand = lines[idx:idx + 5]
            gaps = [cand[pos + 1]["y"] - cand[pos]["y"] for pos in range(4)]
            if any(gap <= 0 for gap in gaps):
                idx += 1
                continue

            avg_gap = sum(gaps) / len(gaps)
            if avg_gap <= 0:
                idx += 1
                continue

            evenly_spaced = max(gaps) <= avg_gap * 1.35 and min(gaps) >= avg_gap * 0.65
            shared_x0 = max(line["x0"] for line in cand)
            shared_x1 = min(line["x1"] for line in cand)
            overlap = shared_x1 - shared_x0
            min_len = min(line["x1"] - line["x0"] for line in cand)
            if evenly_spaced and overlap >= max(width * 0.08, min_len * 0.55):
                staffs.append(
                    {
                        "system": len(staffs) + 1,
                        "track_count": 1,
                        "bbox": [shared_x0, cand[0]["y"], shared_x1, cand[-1]["y"]],
                        "top": cand[0]["y"],
                        "bottom": cand[-1]["y"],
                    }
                )
                idx += 5
                continue
            idx += 1
        return staffs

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

            normalized_chord = SheetMusicAnalyzer._normalize_chord_token(word)
            if SheetMusicAnalyzer._is_chord(normalized_chord):
                items.append(
                    {
                        "type": "chord",
                        "label": normalized_chord,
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
                combined = SheetMusicAnalyzer._normalize_chord_token(f"{current[4]}{nxt[4]}")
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
    def _extract_image_text_items(image_bytes: bytes) -> List[Dict[str, Any]]:
        try:
            from ocrmac import ocrmac
        except ImportError:
            return []

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        items: List[Dict[str, Any]] = []
        time_candidates: List[Dict[str, Any]] = []

        annotations = ocrmac.OCR(image).recognize()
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

                normalized_chord = SheetMusicAnalyzer._normalize_chord_token(word)
                if SheetMusicAnalyzer._is_chord(normalized_chord):
                    items.append(
                        {
                            "type": "chord",
                            "label": normalized_chord,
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
        systems = SheetMusicAnalyzer._extract_pdf_staff_systems(page, width, height)
        if systems:
            return [
                {
                    "system": system["system"],
                    "track_count": 1,
                    "bbox": system["bbox"],
                }
                for system in systems
            ]

        chord_items = [item for item in text_items if item["type"] == "chord"]
        if not chord_items:
            return []
        ranges = SheetMusicAnalyzer._detect_pdf_systems_from_chords(chord_items, int(height))
        return [
            {
                "system": index,
                "track_count": 1,
                "bbox": [0.0, y0, width, y1],
            }
            for index, (y0, y1) in enumerate(ranges, start=1)
        ]

    @staticmethod
    def _extract_pdf_barlines(
        page: fitz.Page,
        page_number: int,
        systems: List[Dict[str, Any]],
        width: float,
        height: float,
    ) -> List[Dict[str, Any]]:
        lines = SheetMusicAnalyzer._extract_vertical_lines_from_page(page, width, height, systems)
        items: List[Dict[str, Any]] = []
        for system in systems:
            x0, top, x1, bottom = system["bbox"]
            tol = max(1.5, (bottom - top) * 0.18)
            for line in lines:
                if line["x"] < x0 or line["x"] > x1:
                    continue
                if abs(line["y0"] - top) > tol or abs(line["y1"] - bottom) > tol:
                    continue
                items.append(
                    {
                        "type": "barline",
                        "label": "Barline",
                        "bbox": SheetMusicAnalyzer._normalize_bbox([line["x"], top, line["x"], bottom], width, height),
                        "page": page_number,
                        "system": system["system"],
                        "group": system["system"] - 1,
                        "track": None,
                        "details": None,
                    }
                )
        return SheetMusicAnalyzer._merge_barline_items(items)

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
    def _extract_vertical_lines_from_page(
        page: fitz.Page,
        width: float,
        height: float,
        systems: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, float]]:
        try:
            drawings = page.get_drawings()
        except Exception:
            return []

        min_line_height = max(height * 0.03, 18)
        if systems:
            staff_heights = [
                float(system["bbox"][3]) - float(system["bbox"][1])
                for system in systems
                if system.get("bbox") and len(system["bbox"]) == 4
            ]
            if staff_heights:
                min_staff_height = min(staff_heights)
                min_line_height = min(min_line_height, max(min_staff_height * 0.7, 10.0))

        lines: List[Dict[str, float]] = []
        for drawing in drawings:
            line_width = float(drawing.get("width") or 1.0)
            for item in drawing.get("items", []):
                op = item[0]
                if op == "l":
                    p1, p2 = item[1], item[2]
                    x0, y0 = float(p1.x), float(p1.y)
                    x1, y1 = float(p2.x), float(p2.y)
                    if abs(x0 - x1) <= max(width * 0.0025, 1.4) and abs(y1 - y0) >= min_line_height:
                        lines.append({
                            "x": (x0 + x1) / 2,
                            "y0": min(y0, y1),
                            "y1": max(y0, y1),
                            "height": abs(y1 - y0),
                            "thickness": line_width,
                        })
                elif op == "re":
                    rect = item[1]
                    rect_width = float(rect.width)
                    rect_height = float(rect.height)
                    if rect_width <= max(width * 0.004, 2.0) and rect_height >= min_line_height:
                        lines.append({
                            "x": float(rect.x0 + rect.x1) / 2,
                            "y0": float(rect.y0),
                            "y1": float(rect.y1),
                            "height": rect_height,
                            "thickness": max(rect_width, line_width),
                        })
        return SheetMusicAnalyzer._merge_vertical_lines(lines, width)

    @staticmethod
    def _merge_vertical_lines(lines: List[Dict[str, float]], width: float) -> List[Dict[str, float]]:
        if not lines:
            return []
        sorted_lines = sorted(lines, key=lambda item: (item["x"], item["y0"]))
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
                current["thickness"] = max(current["thickness"], line["thickness"])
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
    def _collect_systems(staffs: Iterable[Any]) -> List[Dict[str, Any]]:
        staffs = list(staffs)
        systems: List[Dict[str, Any]] = []
        ordered_staffs = sorted(
            staffs,
            key=lambda staff: (
                float(getattr(staff, "y_upper", 0.0)),
                float(getattr(staff, "x_left", 0.0)),
            ),
        )
        for index, staff in enumerate(ordered_staffs, start=1):
            systems.append(
                {
                    "system": index,
                    "track_count": 1,
                    "bbox": [
                        float(getattr(staff, "x_left", 0.0)),
                        float(getattr(staff, "y_upper", 0.0)),
                        float(getattr(staff, "x_right", 0.0)),
                        float(getattr(staff, "y_lower", 0.0)),
                    ],
                    "track": getattr(staff, "track", None),
                    "source_group": getattr(staff, "group", None),
                }
            )
        return systems

    @staticmethod
    def _infer_systems_from_omr_items(items: Iterable[Any]) -> List[Dict[str, Any]]:
        grouped: Dict[Tuple[int, int], List[Any]] = defaultdict(list)
        for item in items:
            bbox = getattr(item, "bbox", None)
            if bbox is None:
                continue
            group = int(getattr(item, "group", 0) or 0)
            track = int(getattr(item, "track", -1) if getattr(item, "track", None) is not None else -1)
            grouped[(group, track)].append(item)

        systems: List[Dict[str, Any]] = []
        for index, ((group, track), group_items) in enumerate(
            sorted(grouped.items(), key=lambda item: min(float(inst.bbox[1]) for inst in item[1])),
            start=1,
        ):
            if not group_items:
                continue
            x0 = min(float(item.bbox[0]) for item in group_items)
            y0 = min(float(item.bbox[1]) for item in group_items)
            x1 = max(float(item.bbox[2]) for item in group_items)
            y1 = max(float(item.bbox[3]) for item in group_items)
            systems.append(
                {
                    "system": index,
                    "track_count": 1,
                    "bbox": [x0, y0, x1, y1],
                    "track": None if track < 0 else track,
                    "source_group": group,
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
                if system.get("track") is not None and item["type"] in {"clef", "note", "rest", "accidental", "key_signature"}:
                    item["track"] = system["track"]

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
    def _normalize_chord_token(word: str) -> str:
        normalized = word.strip()
        normalized = normalized.replace("♭", "b").replace("♯", "#")
        normalized = normalized.replace("△", "maj").replace("Δ", "maj")
        normalized = normalized.replace("−", "-").replace("–", "-").replace("—", "-")
        normalized = re.sub(r"^([A-G][b#]?)-(?=[A-Za-z0-9(])", r"\1m", normalized)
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
    def _ensure_time_signatures(
        items: List[Dict[str, Any]],
        systems: List[Dict[str, Any]],
        prefer_omr: bool = False,
    ) -> List[Dict[str, Any]]:
        inferred = SheetMusicAnalyzer._infer_time_signatures_from_omr(items, systems)

        if prefer_omr and inferred:
            non_time_items = [item for item in items if item["type"] != "time_signature"]
            enriched = non_time_items + inferred
        else:
            has_existing = any(item["type"] == "time_signature" for item in items)
            if has_existing or not inferred:
                return items
            enriched = list(items) + inferred

        enriched.sort(
            key=lambda item: (
                item["page"],
                item.get("system") or 0,
                item["bbox"][1],
                item["bbox"][0],
                SheetMusicAnalyzer.TYPE_PRIORITY.get(item["type"], 99),
            )
        )
        return enriched

    @staticmethod
    def _infer_time_signatures_from_omr(items: List[Dict[str, Any]], systems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        inferred: List[Dict[str, Any]] = []
        for system in systems:
            page = system.get("page")
            system_no = system.get("system")
            system_items = [
                item for item in items
                if item.get("page") == page and item.get("system") == system_no
            ]
            label = SheetMusicAnalyzer._infer_system_time_signature(system, system_items, items)
            if not label:
                continue

            x0, y0, x1, y1 = system["bbox"]
            width = max(0.04, min(0.1, (x1 - x0) * 0.12))
            inferred.append(
                {
                    "type": "time_signature",
                    "label": label,
                    "bbox": [x0, y0, min(x1, x0 + width), y1],
                    "page": page,
                    "system": system_no,
                    "group": system_no - 1 if system_no is not None else None,
                    "track": system.get("track"),
                    "details": {"source": "omr_inferred"},
                }
            )
        return inferred

    @staticmethod
    def _infer_system_time_signature(
        system: Dict[str, Any],
        system_items: List[Dict[str, Any]],
        all_items: List[Dict[str, Any]],
    ) -> Optional[str]:
        rhythmic_items = []
        for item in system_items:
            if item["type"] not in {"note", "rest"}:
                continue
            beat_value = SheetMusicAnalyzer._item_beat_value(item)
            if beat_value is None:
                continue
            center_x = (item["bbox"][0] + item["bbox"][2]) / 2
            rhythmic_items.append((center_x, beat_value, item["type"], str(item.get("label") or "").upper()))

        if len(rhythmic_items) < 2:
            return None
        rhythmic_items.sort(key=lambda entry: entry[0])

        x0, y0, x1, y1 = system["bbox"]
        bar_positions = sorted(
            {
                round((item["bbox"][0] + item["bbox"][2]) / 2, 4)
                for item in all_items
                if item["page"] == system.get("page")
                and item["type"] == "barline"
                and item["bbox"][1] <= y1
                and item["bbox"][3] >= y0
                and x0 <= ((item["bbox"][0] + item["bbox"][2]) / 2) <= x1
            }
        )

        boundaries = [x0]
        boundaries.extend(bar_positions)
        boundaries.append(x1)
        boundaries = SheetMusicAnalyzer._normalize_boundaries(boundaries, x0, x1)

        measure_beats: List[float] = []
        if len(boundaries) >= 3:
            for left, right in zip(boundaries, boundaries[1:]):
                if right - left < 0.03:
                    continue
                total = sum(
                    beat for center, beat, _, _ in rhythmic_items
                    if left <= center <= right
                )
                if total > 0.25:
                    measure_beats.append(total)

        if not measure_beats:
            total = sum(beat for _, beat, _, _ in rhythmic_items)
            if total <= 0.25:
                return None
            measure_beats.append(total)

        target = float(np.median(measure_beats))
        eighth_like = sum(1 for _, _, _, label in rhythmic_items if label in {"EIGHTH", "SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOURTH", "TRIPLET"})
        quarter_like = sum(1 for _, _, _, label in rhythmic_items if label in {"QUARTER", "HALF", "WHOLE", "HALF_OR_WHOLE"})

        candidates = [
            ("4/4", 4.0),
            ("3/4", 3.0),
            ("2/4", 2.0),
            ("6/8", 3.0 if eighth_like > quarter_like else 3.2),
            ("12/8", 6.0 if eighth_like > quarter_like else 6.4),
        ]
        best_label = None
        best_diff = None
        for label, beats in candidates:
            diff = abs(target - beats)
            if best_diff is None or diff < best_diff:
                best_label = label
                best_diff = diff

        if best_diff is None or best_diff > 1.0:
            rounded = max(1, int(round(target)))
            best_label = f"{rounded}/4"
        return best_label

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
            barlines = [
                item
                for item in items
                if item["page"] == page
                and item["type"] == "barline"
                and item["bbox"][1] <= system["bbox"][3]
                and item["bbox"][3] >= system["bbox"][1]
            ]
            time_signatures = [item for item in system_items if item["type"] == "time_signature"]

            rhythmic_boundaries = SheetMusicAnalyzer._derive_rhythm_boundaries(system, system_items, time_signatures)
            if not chords and not barlines and not rhythmic_boundaries:
                continue

            normalized_boundaries = SheetMusicAnalyzer._derive_measure_boundaries(
                system,
                barlines,
                chords,
                system_items,
                time_signatures,
            )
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
        system_items: List[Dict[str, Any]],
        time_signatures: List[Dict[str, Any]],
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

        rhythm_boundaries = SheetMusicAnalyzer._derive_rhythm_boundaries(system, system_items, time_signatures)
        if len(bar_positions) >= 3:
            return SheetMusicAnalyzer._merge_boundary_candidates(
                [left_edge, *bar_positions, right_edge],
                rhythm_boundaries,
                left_edge,
                right_edge,
            )

        if chord_centers:
            groups = SheetMusicAnalyzer._group_chords_for_measures(chord_centers)
            boundaries = [left_edge]
            for current, nxt in zip(groups, groups[1:]):
                boundaries.append((current[-1] + nxt[0]) / 2)
            boundaries.append(right_edge)
            return SheetMusicAnalyzer._merge_boundary_candidates(boundaries, rhythm_boundaries, left_edge, right_edge)

        return SheetMusicAnalyzer._merge_boundary_candidates([left_edge, right_edge], rhythm_boundaries, left_edge, right_edge)

    @staticmethod
    def _derive_rhythm_boundaries(
        system: Dict[str, Any],
        system_items: List[Dict[str, Any]],
        time_signatures: List[Dict[str, Any]],
    ) -> List[float]:
        beats_per_measure = SheetMusicAnalyzer._beats_per_measure(time_signatures)
        if beats_per_measure is None:
            return []

        rhythmic_items = []
        for item in system_items:
            if item["type"] not in {"note", "rest"}:
                continue
            beat_value = SheetMusicAnalyzer._item_beat_value(item)
            if beat_value is None:
                continue
            center_x = (item["bbox"][0] + item["bbox"][2]) / 2
            rhythmic_items.append((center_x, beat_value))

        if len(rhythmic_items) < 2:
            return []

        rhythmic_items.sort(key=lambda item: item[0])
        tolerance = max(0.008, (float(system["bbox"][2]) - float(system["bbox"][0])) * 0.015)

        grouped: List[List[Tuple[float, float]]] = [[rhythmic_items[0]]]
        for center_x, beat_value in rhythmic_items[1:]:
            if abs(center_x - grouped[-1][-1][0]) <= tolerance:
                grouped[-1].append((center_x, beat_value))
            else:
                grouped.append([(center_x, beat_value)])

        events = [
            (
                sum(center for center, _ in group) / len(group),
                max(value for _, value in group),
            )
            for group in grouped
        ]
        if len(events) < 2:
            return []

        boundaries: List[float] = []
        accumulated = 0.0
        threshold = max(0.2, beats_per_measure * 0.12)
        for idx, (center_x, beat_value) in enumerate(events[:-1]):
            accumulated += beat_value
            next_center = events[idx + 1][0]
            if accumulated + threshold < beats_per_measure:
                continue
            if abs(accumulated - beats_per_measure) <= threshold or accumulated >= beats_per_measure:
                boundaries.append((center_x + next_center) / 2)
                accumulated = 0.0

        return boundaries

    @staticmethod
    def _beats_per_measure(time_signatures: List[Dict[str, Any]]) -> Optional[float]:
        if not time_signatures:
            return None
        label = time_signatures[0].get("label")
        if not label:
            return None
        match = re.search(r"(\d+)\s*/\s*(\d+)", label)
        if not match:
            return None
        numerator = int(match.group(1))
        denominator = int(match.group(2))
        if denominator <= 0:
            return None
        return numerator * (4.0 / denominator)

    @staticmethod
    def _item_beat_value(item: Dict[str, Any]) -> Optional[float]:
        note_values = {
            "WHOLE": 4.0,
            "HALF": 2.0,
            "HALF_OR_WHOLE": 2.0,
            "QUARTER": 1.0,
            "EIGHTH": 0.5,
            "SIXTEENTH": 0.25,
            "THIRTY_SECOND": 0.125,
            "SIXTY_FOURTH": 0.0625,
            "TRIPLET": 1.0 / 3.0,
        }
        rest_values = {
            "WHOLE": 4.0,
            "WHOLE_HALF": 2.0,
            "HALF": 2.0,
            "QUARTER": 1.0,
            "EIGHTH": 0.5,
            "SIXTEENTH": 0.25,
            "THIRTY_SECOND": 0.125,
            "SIXTY_FOURTH": 0.0625,
        }
        label = str(item.get("label") or "").upper()
        if item["type"] == "note":
            value = note_values.get(label)
        elif item["type"] == "rest":
            value = rest_values.get(label)
        else:
            value = None
        if value is None:
            return None

        details = item.get("details") or {}
        has_dot = str(details.get("has_dot", "")).lower() == "true"
        if has_dot:
            value *= 1.5
        return value

    @staticmethod
    def _merge_boundary_candidates(
        base_boundaries: List[float],
        extra_boundaries: List[float],
        left_edge: float,
        right_edge: float,
    ) -> List[float]:
        merged = list(base_boundaries)
        for boundary in extra_boundaries:
            if any(abs(boundary - current) <= 0.045 for current in merged):
                continue
            merged.append(boundary)
        return SheetMusicAnalyzer._normalize_boundaries(merged, left_edge, right_edge)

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
