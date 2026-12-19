"""Batch spreadsheet test runner supporting .ods, .xlsx, and .csv files.

Reads natural-language browser instructions from spreadsheet rows, runs each
test case in a fresh browser session via BrowserAgentApplication, and updates
Result and Summary columns incrementally after every test case.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import openpyxl
from openpyxl.styles import Alignment, Font
from pydantic import BaseModel, ConfigDict, Field

from agent.replay import parse_playwright_steps_json, serialize_playwright_steps
from reporting.report_generator import ReportStatus, TaskReport
from reporting.terminal_logger import sanitize_terminal_text

if TYPE_CHECKING:
    from main import BrowserAgentApplication

_ODS_OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_ODS_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODS_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_ODS_CALCEXT_NS = "urn:org:documentfoundation:names:experimental:calc:xmlns:calcext:1.0"

_INSTRUCTION_HEADERS = frozenset(
    {
        "instruction",
        "instructions",
        "steps",
        "test steps",
        "task reproduce steps",
        "reproduce steps",
        "test instructions",
        "test scenario",
        "prompt",
        "scenario",
        "script",
    }
)
_FEATURE_HEADERS = frozenset({"feature", "module", "form", "page", "category", "section"})
_TITLE_HEADERS = frozenset({"test case", "testcase", "title", "name", "case", "test name"})
_RESULT_HEADERS = frozenset({"result", "status", "outcome", "pass/fail", "execution status"})
_SUMMARY_HEADERS = frozenset({"summary", "details", "notes", "remarks", "output", "reason"})
_STEPS_HEADERS = frozenset(
    {"playwright steps", "playwright json", "json steps", "steps json", "recorded steps"}
)
_PLAYWRIGHT_RESULT_HEADERS = frozenset(
    {"playwright result", "playwright status", "replay result", "replay status"}
)

_ACTION_HINT_WORDS = frozenset(
    {
        "open",
        "navigate",
        "go",
        "click",
        "type",
        "enter",
        "fill",
        "select",
        "check",
        "uncheck",
        "verify",
        "submit",
        "search",
        "login",
        "log in",
        "press",
        "scroll",
        "wait",
    }
)


class SpreadsheetError(RuntimeError):
    """Raised when a spreadsheet cannot be parsed or updated."""


class SpreadsheetTestCase(BaseModel):
    """Single natural-language test case extracted from a spreadsheet row."""

    model_config = ConfigDict(extra="forbid")

    row_number: int = Field(ge=1)  # 1-based spreadsheet row
    feature: str = ""
    title: str = ""
    instruction: str = Field(min_length=1)
    existing_result: str = ""
    existing_steps_raw: str = ""


class SpreadsheetLayout(BaseModel):
    """Resolved sheet name and 0-based column indices for batch execution."""

    model_config = ConfigDict(extra="forbid")

    sheet_name: str
    header_row_1based: int = 1
    has_header: bool = False
    feature_col: Optional[int] = None
    title_col: Optional[int] = None
    instruction_col: int
    result_col: int
    summary_col: int
    steps_col: int
    playwright_result_col: int
    write_result_header: bool = False
    write_summary_header: bool = False
    write_steps_header: bool = False
    write_playwright_result_header: bool = False


class BatchCaseOutcome(BaseModel):
    """Execution result for a single spreadsheet row."""

    model_config = ConfigDict(extra="forbid")

    row_number: int
    feature: str = ""
    title: str = ""
    status: ReportStatus
    execution_mode: str = "AI Agent"
    summary: str
    duration_seconds: float = 0.0
    json_report: Optional[str] = None
    md_report: Optional[str] = None


class BatchExecutionResult(BaseModel):
    """Aggregate summary for a batch spreadsheet run."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    output_path: str
    sheet_name: str
    total_cases: int
    succeeded: int = 0
    partial_success: int = 0
    failed: int = 0
    blocked: int = 0
    replayed_count: int = 0
    llm_count: int = 0
    outcomes: list[BatchCaseOutcome] = Field(default_factory=list)


def parse_row_filter(raw: Optional[str]) -> Optional[set[int]]:
    """Parse CLI row filter like '2,3,6-8' into a set of 1-based row integers."""
    if not raw or not raw.strip():
        return None
    selected: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            try:
                start_i = int(start_s.strip())
                end_i = int(end_s.strip())
            except ValueError as exc:
                raise SpreadsheetError(f"Invalid row range '{token}': {exc}") from exc
            if start_i < 1 or end_i < start_i:
                raise SpreadsheetError(f"Invalid row range '{token}'.")
            selected.update(range(start_i, end_i + 1))
        else:
            try:
                val = int(token)
            except ValueError as exc:
                raise SpreadsheetError(f"Invalid row number '{token}': {exc}") from exc
            if val < 1:
                raise SpreadsheetError(f"Row number must be >= 1, got {val}.")
            selected.add(val)
    return selected or None


def _looks_like_instruction(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    # Never classify serialized JSON step arrays/objects as natural-language instructions
    if cleaned.startswith(("[", "{")):
        return False
    if "\n" in cleaned and len(cleaned) >= 15:
        return True
    lowered = cleaned.lower()
    if len(cleaned) >= 20 and any(word in lowered for word in _ACTION_HINT_WORDS):
        return True
    return False


def _detect_layout(
    rows: list[list[str]],
    *,
    sheet_name: str,
    instruction_col_override: Optional[int] = None,
    result_col_override: Optional[int] = None,
    summary_col_override: Optional[int] = None,
    steps_col_override: Optional[int] = None,
    playwright_result_col_override: Optional[int] = None,
) -> SpreadsheetLayout:
    if not rows:
        raise SpreadsheetError(f"Sheet '{sheet_name}' is empty.")

    row1 = [c.strip().lower() for c in rows[0]] if rows else []
    instruction_col: Optional[int] = instruction_col_override
    feature_col: Optional[int] = None
    title_col: Optional[int] = None
    result_col: Optional[int] = result_col_override
    summary_col: Optional[int] = summary_col_override
    steps_col: Optional[int] = steps_col_override
    playwright_result_col: Optional[int] = playwright_result_col_override

    header_matches = 0
    for idx, cell in enumerate(row1):
        if not cell:
            continue
        if cell in _INSTRUCTION_HEADERS and instruction_col is None:
            instruction_col = idx
            header_matches += 1
        elif cell in _FEATURE_HEADERS and feature_col is None:
            feature_col = idx
            header_matches += 1
        elif cell in _TITLE_HEADERS and title_col is None:
            title_col = idx
            header_matches += 1
        elif cell in _RESULT_HEADERS and result_col is None:
            result_col = idx
            header_matches += 1
        elif cell in _SUMMARY_HEADERS and summary_col is None:
            summary_col = idx
            header_matches += 1
        elif cell in _STEPS_HEADERS and steps_col is None:
            steps_col = idx
            header_matches += 1
        elif cell in _PLAYWRIGHT_RESULT_HEADERS and playwright_result_col is None:
            playwright_result_col = idx
            header_matches += 1

    has_header = header_matches >= 2 or (
        instruction_col is not None and row1[instruction_col] in _INSTRUCTION_HEADERS
    )

    data_rows = rows[1:] if has_header else rows
    if instruction_col is None:
        # Score non-reserved columns by instruction-like multi-line / long text frequency
        reserved_cols = {
            c
            for c in (
                feature_col,
                title_col,
                result_col,
                summary_col,
                steps_col,
                playwright_result_col,
            )
            if c is not None
        }
        max_cols = max((len(r) for r in data_rows), default=0)
        best_col = None
        best_score = -1.0
        for col_idx in range(max_cols):
            if col_idx in reserved_cols:
                continue
            vals = [r[col_idx].strip() for r in data_rows if col_idx < len(r) and r[col_idx].strip()]
            if not vals:
                continue
            instr_hits = sum(1 for v in vals if _looks_like_instruction(v))
            avg_len = sum(len(v) for v in vals) / len(vals)
            score = instr_hits * 1000.0 + avg_len
            if score > best_score:
                best_score = score
                best_col = col_idx
        if best_col is None:
            raise SpreadsheetError(
                f"Could not detect an instruction column in sheet '{sheet_name}'."
            )
        instruction_col = best_col

    if feature_col is None and instruction_col >= 1:
        feature_col = 0
    if title_col is None and instruction_col >= 2:
        title_col = 1

    # Determine Result & Summary columns cleanly without overwriting existing data columns
    max_used_col = instruction_col
    for r in rows:
        for idx, val in enumerate(r):
            if val.strip():
                max_used_col = max(max_used_col, idx)

    if result_col is None:
        result_col = max_used_col + 1
    if summary_col is None:
        summary_col = result_col + 1
    if steps_col is None:
        steps_col = max(max_used_col, result_col, summary_col) + 1
    if playwright_result_col is None:
        playwright_result_col = max(max_used_col, result_col, summary_col, steps_col) + 1

    write_result_header = not (result_col < len(row1) and row1[result_col] in _RESULT_HEADERS)
    write_summary_header = not (summary_col < len(row1) and row1[summary_col] in _SUMMARY_HEADERS)
    write_steps_header = not (steps_col < len(row1) and row1[steps_col] in _STEPS_HEADERS)
    write_playwright_result_header = not (
        playwright_result_col < len(row1)
        and row1[playwright_result_col] in _PLAYWRIGHT_RESULT_HEADERS
    )

    return SpreadsheetLayout(
        sheet_name=sheet_name,
        header_row_1based=1,
        has_header=has_header,
        feature_col=feature_col,
        title_col=title_col,
        instruction_col=instruction_col,
        result_col=result_col,
        summary_col=summary_col,
        steps_col=steps_col,
        playwright_result_col=playwright_result_col,
        write_result_header=write_result_header,
        write_summary_header=write_summary_header,
        write_steps_header=write_steps_header,
        write_playwright_result_header=write_playwright_result_header,
    )


def _extract_cases(
    rows: list[list[str]],
    layout: SpreadsheetLayout,
    *,
    row_filter: Optional[set[int]] = None,
    limit: Optional[int] = None,
) -> list[SpreadsheetTestCase]:
    start_idx = 1 if layout.has_header else 0
    cases: list[SpreadsheetTestCase] = []

    for zero_idx in range(start_idx, len(rows)):
        row_num = zero_idx + 1
        if row_filter is not None and row_num not in row_filter:
            continue

        row = rows[zero_idx]
        instr = row[layout.instruction_col].strip() if layout.instruction_col < len(row) else ""
        if not _looks_like_instruction(instr):
            continue

        feature = (
            row[layout.feature_col].strip()
            if layout.feature_col is not None and layout.feature_col < len(row)
            else ""
        )
        title = (
            row[layout.title_col].strip()
            if layout.title_col is not None and layout.title_col < len(row)
            else ""
        )
        existing_result = row[layout.result_col].strip() if layout.result_col < len(row) else ""
        existing_steps_raw = row[layout.steps_col].strip() if layout.steps_col < len(row) else ""
        cases.append(
            SpreadsheetTestCase(
                row_number=row_num,
                feature=feature,
                title=title,
                instruction=instr,
                existing_result=existing_result,
                existing_steps_raw=existing_steps_raw,
            )
        )
        if limit is not None and len(cases) >= limit:
            break

    return cases


# ---------------------------------------------------------------------------
# Format-specific Readers & Writers (.ods, .xlsx, .csv)
# ---------------------------------------------------------------------------


def _read_ods_rows(path: Path, sheet_name: Optional[str]) -> tuple[str, list[list[str]]]:
    with zipfile.ZipFile(path, "r") as zf:
        if "content.xml" not in zf.namelist():
            raise SpreadsheetError(f"Invalid .ods archive (missing content.xml): {path}")
        root = ET.fromstring(zf.read("content.xml"))

    ns = {"table": _ODS_TABLE_NS, "text": _ODS_TEXT_NS}
    tables = root.findall(".//table:table", ns)
    if not tables:
        raise SpreadsheetError(f"No sheets found in .ods file: {path}")

    target_table = tables[0]
    if sheet_name:
        matched = [
            t for t in tables if t.attrib.get(f"{{{_ODS_TABLE_NS}}}name") == sheet_name
        ]
        if not matched:
            available = [t.attrib.get(f"{{{_ODS_TABLE_NS}}}name", "") for t in tables]
            raise SpreadsheetError(
                f"Sheet '{sheet_name}' not found in {path}. Available: {available}"
            )
        target_table = matched[0]

    resolved_name = target_table.attrib.get(f"{{{_ODS_TABLE_NS}}}name", "Sheet1")
    rows: list[list[str]] = []

    for row_el in target_table.findall("table:table-row", ns):
        rep_rows = int(row_el.attrib.get(f"{{{_ODS_TABLE_NS}}}number-rows-repeated", "1"))
        row_vals: list[str] = []
        for cell_el in row_el.findall("table:table-cell", ns):
            rep_cols = int(
                cell_el.attrib.get(f"{{{_ODS_TABLE_NS}}}number-columns-repeated", "1")
            )
            paragraphs = ["".join(p.itertext()) for p in cell_el.findall("text:p", ns)]
            val = "\n".join(paragraphs).strip()
            if rep_cols > 50 and not val:
                continue
            row_vals.extend([val] * rep_cols)

        while row_vals and row_vals[-1] == "":
            row_vals.pop()

        if rep_rows > 50 and not any(row_vals):
            continue
        for _ in range(rep_rows):
            rows.append(list(row_vals))

    return resolved_name, rows


def _ods_set_cell_text(cell_el: ET.Element, text_val: str) -> None:
    cell_el.attrib[f"{{{_ODS_OFFICE_NS}}}value-type"] = "string"
    for attr in list(cell_el.attrib.keys()):
        if attr.endswith("}value") or attr.endswith("}date-value"):
            del cell_el.attrib[attr]
    for child in list(cell_el):
        if child.tag == f"{{{_ODS_TEXT_NS}}}p":
            cell_el.remove(child)
    lines = text_val.split("\n") if text_val else [""]
    for line in lines:
        p = ET.SubElement(cell_el, f"{{{_ODS_TEXT_NS}}}p")
        p.text = line


def _ods_ensure_row(table_el: ET.Element, target_row_idx_0: int) -> ET.Element:
    """Locate or expand repeated rows so ``target_row_idx_0`` has a dedicated <table:table-row>."""
    row_tag = f"{{{_ODS_TABLE_NS}}}table-row"
    rep_attr = f"{{{_ODS_TABLE_NS}}}number-rows-repeated"

    children = list(table_el)
    current_row = 0
    last_row_pos = -1

    for pos, elem in enumerate(children):
        if elem.tag != row_tag:
            continue
        last_row_pos = pos
        rep = int(elem.attrib.get(rep_attr, "1"))
        if current_row <= target_row_idx_0 < current_row + rep:
            if rep == 1:
                return elem
            # Split repeated row block around target_row_idx_0
            offset = target_row_idx_0 - current_row
            table_el.remove(elem)
            insert_at = pos
            if offset > 0:
                before = ET.fromstring(ET.tostring(elem))
                before.attrib[rep_attr] = str(offset)
                table_el.insert(insert_at, before)
                insert_at += 1

            target_el = ET.fromstring(ET.tostring(elem))
            target_el.attrib.pop(rep_attr, None)
            table_el.insert(insert_at, target_el)
            insert_at += 1

            remaining = rep - offset - 1
            if remaining > 0:
                after = ET.fromstring(ET.tostring(elem))
                after.attrib[rep_attr] = str(remaining)
                table_el.insert(insert_at, after)
            return target_el
        current_row += rep

    # Append missing rows if target is beyond existing XML rows
    insert_pos = last_row_pos + 1 if last_row_pos >= 0 else len(children)
    missing = target_row_idx_0 - current_row
    if missing > 0:
        filler = ET.Element(row_tag, {rep_attr: str(missing)})
        table_el.insert(insert_pos, filler)
        insert_pos += 1
    new_row = ET.Element(row_tag)
    table_el.insert(insert_pos, new_row)
    return new_row


def _ods_set_row_cell(row_el: ET.Element, target_col_idx_0: int, text_val: str) -> None:
    cell_tag = f"{{{_ODS_TABLE_NS}}}table-cell"
    rep_attr = f"{{{_ODS_TABLE_NS}}}number-columns-repeated"

    children = list(row_el)
    current_col = 0
    for pos, elem in enumerate(children):
        if elem.tag != cell_tag and elem.tag != f"{{{_ODS_TABLE_NS}}}covered-table-cell":
            continue
        rep = int(elem.attrib.get(rep_attr, "1"))
        if current_col <= target_col_idx_0 < current_col + rep:
            if rep == 1:
                _ods_set_cell_text(elem, text_val)
                return
            offset = target_col_idx_0 - current_col
            row_el.remove(elem)
            insert_at = pos
            if offset > 0:
                before = ET.fromstring(ET.tostring(elem))
                before.attrib[rep_attr] = str(offset)
                row_el.insert(insert_at, before)
                insert_at += 1

            target_cell = ET.fromstring(ET.tostring(elem))
            target_cell.attrib.pop(rep_attr, None)
            _ods_set_cell_text(target_cell, text_val)
            row_el.insert(insert_at, target_cell)
            insert_at += 1

            remaining = rep - offset - 1
            if remaining > 0:
                after = ET.fromstring(ET.tostring(elem))
                after.attrib[rep_attr] = str(remaining)
                row_el.insert(insert_at, after)
            return
        current_col += rep

    missing = target_col_idx_0 - current_col
    if missing > 0:
        row_el.append(ET.Element(cell_tag, {rep_attr: str(missing)}))
    new_cell = ET.Element(cell_tag)
    _ods_set_cell_text(new_cell, text_val)
    row_el.append(new_cell)


def _write_ods_updates(
    source_path: Path,
    dest_path: Path,
    sheet_name: str,
    updates: dict[tuple[int, int], str],  # (row_0based, col_0based) -> text
) -> None:
    with zipfile.ZipFile(source_path, "r") as zf:
        raw_content = zf.read("content.xml")
        entries: list[tuple[zipfile.ZipInfo, bytes]] = []
        for info in zf.infolist():
            if info.filename != "content.xml":
                entries.append((info, zf.read(info.filename)))

    # Register all original XML namespaces so LibreOffice/Excel prefixes are preserved
    for _event, (prefix, uri) in ET.iterparse(io.BytesIO(raw_content), events=["start-ns"]):
        ET.register_namespace(prefix, uri)

    root = ET.fromstring(raw_content)
    tables = root.findall(f".//{{{_ODS_TABLE_NS}}}table")
    target_table = next(
        (t for t in tables if t.attrib.get(f"{{{_ODS_TABLE_NS}}}name") == sheet_name),
        tables[0],
    )

    for (r_idx, c_idx), value in sorted(updates.items()):
        row_el = _ods_ensure_row(target_table, r_idx)
        _ods_set_row_cell(row_el, c_idx, value)

    updated_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".ods", dir=str(dest_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w") as out_zip:
            # OpenDocument requires 'mimetype' to be first and uncompressed
            mimetype_entry = next(((i, b) for i, b in entries if i.filename == "mimetype"), None)
            if mimetype_entry is not None:
                out_zip.writestr("mimetype", mimetype_entry[1], compress_type=zipfile.ZIP_STORED)

            for info, data in entries:
                if info.filename == "mimetype":
                    continue
                out_zip.writestr(info.filename, data, compress_type=zipfile.ZIP_DEFLATED)

            out_zip.writestr("content.xml", updated_xml, compress_type=zipfile.ZIP_DEFLATED)

        shutil.move(str(tmp_path), str(dest_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _read_xlsx_rows(path: Path, sheet_name: Optional[str]) -> tuple[str, list[list[str]]]:
    wb = openpyxl.load_workbook(path, data_only=True)
    try:
        if sheet_name:
            if sheet_name not in wb.sheetnames:
                raise SpreadsheetError(
                    f"Sheet '{sheet_name}' not found in {path}. Available: {wb.sheetnames}"
                )
            ws = wb[sheet_name]
        else:
            ws = wb.active

        rows: list[list[str]] = []
        for row in ws.iter_rows(values_only=True):
            vals = ["" if v is None else str(v).strip() for v in row]
            while vals and vals[-1] == "":
                vals.pop()
            rows.append(vals)
        return ws.title, rows
    finally:
        wb.close()


def _write_xlsx_updates(
    source_path: Path,
    dest_path: Path,
    sheet_name: str,
    updates: dict[tuple[int, int], str],
    *,
    header_row_0: int = 0,
) -> None:
    wb = openpyxl.load_workbook(source_path)
    try:
        ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.active
        for (r_idx, c_idx), val in updates.items():
            cell = ws.cell(row=r_idx + 1, column=c_idx + 1)
            cell.value = val
            if r_idx == header_row_0:
                cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        # Ensure readable column widths for Result & Summary
        cols_updated = {c for _, c in updates.keys()}
        for c_idx in cols_updated:
            col_letter = openpyxl.utils.get_column_letter(c_idx + 1)
            cur_w = ws.column_dimensions[col_letter].width or 0
            ws.column_dimensions[col_letter].width = max(cur_w, 20 if c_idx == min(cols_updated) else 55)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(dest_path)
    finally:
        wb.close()


def _read_csv_rows(path: Path) -> tuple[str, list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [[c.strip() for c in row] for row in csv.reader(f)]
    return "CSV", rows


def _write_csv_updates(
    source_path: Path,
    dest_path: Path,
    updates: dict[tuple[int, int], str],
) -> None:
    _, rows = _read_csv_rows(source_path)
    for (r_idx, c_idx), val in updates.items():
        while len(rows) <= r_idx:
            rows.append([])
        while len(rows[r_idx]) <= c_idx:
            rows[r_idx].append("")
        rows[r_idx][c_idx] = val

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def load_spreadsheet_cases(
    path: Path,
    *,
    sheet_name: Optional[str] = None,
    row_filter: Optional[set[int]] = None,
    limit: Optional[int] = None,
    instruction_col: Optional[int] = None,
    result_col: Optional[int] = None,
    summary_col: Optional[int] = None,
    steps_col: Optional[int] = None,
    playwright_result_col: Optional[int] = None,
) -> tuple[SpreadsheetLayout, list[SpreadsheetTestCase]]:
    """Load test cases and detect column layout from .ods, .xlsx, or .csv."""
    if not path.is_file():
        raise SpreadsheetError(f"Spreadsheet file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".ods":
        resolved_sheet, rows = _read_ods_rows(path, sheet_name)
    elif suffix in {".xlsx", ".xlsm"}:
        resolved_sheet, rows = _read_xlsx_rows(path, sheet_name)
    elif suffix == ".csv":
        resolved_sheet, rows = _read_csv_rows(path)
    else:
        raise SpreadsheetError(
            f"Unsupported spreadsheet format '{path.suffix}'. Supported formats: .ods, .xlsx, .csv"
        )

    layout = _detect_layout(
        rows,
        sheet_name=resolved_sheet,
        instruction_col_override=instruction_col,
        result_col_override=result_col,
        summary_col_override=summary_col,
        steps_col_override=steps_col,
        playwright_result_col_override=playwright_result_col,
    )
    cases = _extract_cases(rows, layout, row_filter=row_filter, limit=limit)
    return layout, cases


def save_spreadsheet_updates(
    source_path: Path,
    dest_path: Path,
    layout: SpreadsheetLayout,
    updates: dict[tuple[int, int], str],
) -> None:
    """Persist cell updates to .ods, .xlsx, or .csv."""
    if not updates:
        return
    suffix = dest_path.suffix.lower()
    if suffix == ".ods":
        _write_ods_updates(source_path, dest_path, layout.sheet_name, updates)
    elif suffix in {".xlsx", ".xlsm"}:
        _write_xlsx_updates(source_path, dest_path, layout.sheet_name, updates)
    elif suffix == ".csv":
        _write_csv_updates(source_path, dest_path, updates)
    else:
        raise SpreadsheetError(f"Unsupported output format '{dest_path.suffix}'.")


def format_spreadsheet_summary(
    report: TaskReport,
    *,
    secrets: Sequence[str] = (),
    execution_mode: str = "AI Agent",
) -> str:
    """Format a concise, secret-safe summary string for the spreadsheet Summary column."""
    clean_summary = sanitize_terminal_text(report.summary, secrets).strip()
    stats = (
        f"[Mode: {execution_mode} | Verified: {len(report.verified_actions)}, "
        f"Failed: {len(report.failed_actions)}, "
        f"Duration: {report.duration_seconds:.1f}s]"
    )
    combined = f"{clean_summary} {stats}".strip()
    if len(combined) > 1200:
        combined = combined[:1197] + "..."
    return combined


class BatchSpreadsheetRunner:
    """Executes all test cases from a spreadsheet and writes results back row by row."""

    def __init__(
        self,
        app: "BrowserAgentApplication",
        *,
        secrets: Sequence[str] = (),
    ) -> None:
        self._app = app
        self._secrets = [s for s in secrets if s]

    async def run_file(
        self,
        source_path: Path,
        *,
        output_path: Optional[Path] = None,
        sheet_name: Optional[str] = None,
        row_filter: Optional[set[int]] = None,
        limit: Optional[int] = None,
        start_url: Optional[str] = None,
        auto_login: bool = False,
    ) -> BatchExecutionResult:
        """Execute test cases from ``source_path`` and update Result, Summary & Playwright Steps."""
        src = Path(source_path)
        dest = Path(output_path) if output_path is not None else src
        layout, cases = load_spreadsheet_cases(
            src,
            sheet_name=sheet_name,
            row_filter=row_filter,
            limit=limit,
        )

        if not cases:
            raise SpreadsheetError(f"No executable test case rows found in {src}.")

        # Prepare initial header updates if Result/Summary/Playwright Steps headers aren't present yet
        header_updates: dict[tuple[int, int], str] = {}
        header_row_0 = layout.header_row_1based - 1
        if layout.write_result_header:
            header_updates[(header_row_0, layout.result_col)] = "Result"
        if layout.write_summary_header:
            header_updates[(header_row_0, layout.summary_col)] = "Summary"
        if layout.write_steps_header:
            header_updates[(header_row_0, layout.steps_col)] = "Playwright Steps"
        if layout.write_playwright_result_header:
            header_updates[(header_row_0, layout.playwright_result_col)] = "Playwright Result"

        # Determine which rows already have SUCCESS + valid saved Playwright JSON steps
        execution_plan: list[tuple[SpreadsheetTestCase, Optional[list[dict[str, Any]]]]] = []
        for tc in cases:
            saved_steps = (
                parse_playwright_steps_json(tc.existing_steps_raw)
                if tc.existing_result.strip().upper() == "SUCCESS"
                else None
            )
            execution_plan.append((tc, saved_steps))

        needs_llm = any(steps is None for _, steps in execution_plan)
        if needs_llm and not self._app.connectivity_verified:
            await self._app.check_connectivity()

        # If writing to a separate output path, copy source first so incremental saves work on dest
        if dest != src:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        active_source = dest

        if header_updates:
            save_spreadsheet_updates(active_source, dest, layout, header_updates)

        self._app.terminal.info(
            f"Loaded {len(cases)} test case(s) from '{src.name}' (sheet='{layout.sheet_name}')."
        )

        outcomes: list[BatchCaseOutcome] = []
        counts = {
            ReportStatus.SUCCESS: 0,
            ReportStatus.PARTIAL_SUCCESS: 0,
            ReportStatus.FAILED: 0,
            ReportStatus.BLOCKED: 0,
        }
        replayed_count = 0
        llm_count = 0

        for idx, (tc, saved_steps) in enumerate(execution_plan, start=1):
            label = f"{tc.feature} — {tc.title}".strip(" —") or f"Row {tc.row_number}"
            if saved_steps is not None:
                mode_label = "Playwright Replay"
                replayed_count += 1
                self._app.terminal.info(
                    f"Batch [{idx}/{len(cases)}] Replaying Row {tc.row_number} via Playwright JSON "
                    f"({len(saved_steps)} step(s), 0 LLM calls): {label}"
                )
                report, json_path, md_path = await self._app.replay_steps(
                    tc.instruction,
                    saved_steps,
                    start_url=start_url,
                )
            else:
                mode_label = "AI Agent"
                llm_count += 1
                self._app.terminal.info(
                    f"Batch [{idx}/{len(cases)}] Running Row {tc.row_number} via AI Agent (LLM): {label}"
                )
                report, json_path, md_path = await self._app.execute_instruction(
                    tc.instruction,
                    start_url=start_url,
                    auto_login=auto_login,
                )

            counts[report.status] += 1
            summary_cell = format_spreadsheet_summary(
                report, secrets=self._secrets, execution_mode=mode_label
            )
            row_0 = tc.row_number - 1
            if saved_steps is not None:
                # Preserve the AI Agent's existing Result & Summary; record replay outcome in Playwright Result
                if report.status == ReportStatus.SUCCESS:
                    pw_result_cell = report.status.value
                else:
                    clean_err = sanitize_terminal_text(report.summary, self._secrets).strip()
                    pw_result_cell = f"{report.status.value}: {clean_err}" if clean_err else report.status.value
                    if len(pw_result_cell) > 600:
                        pw_result_cell = pw_result_cell[:597] + "..."
                row_updates: dict[tuple[int, int], str] = {
                    (row_0, layout.playwright_result_col): pw_result_cell,
                }
            else:
                row_updates = {
                    (row_0, layout.result_col): report.status.value,
                    (row_0, layout.summary_col): summary_cell,
                }
                if report.status == ReportStatus.SUCCESS and report.recorded_steps:
                    row_updates[(row_0, layout.steps_col)] = serialize_playwright_steps(
                        report.recorded_steps
                    )

            # Save immediately after each row so partial progress is never lost
            save_spreadsheet_updates(active_source, dest, layout, row_updates)

            outcomes.append(
                BatchCaseOutcome(
                    row_number=tc.row_number,
                    feature=tc.feature,
                    title=tc.title,
                    status=report.status,
                    execution_mode=mode_label,
                    summary=summary_cell,
                    duration_seconds=report.duration_seconds,
                    json_report=str(json_path),
                    md_report=str(md_path),
                )
            )

        return BatchExecutionResult(
            source_path=str(src),
            output_path=str(dest),
            sheet_name=layout.sheet_name,
            total_cases=len(cases),
            succeeded=counts[ReportStatus.SUCCESS],
            partial_success=counts[ReportStatus.PARTIAL_SUCCESS],
            failed=counts[ReportStatus.FAILED],
            blocked=counts[ReportStatus.BLOCKED],
            replayed_count=replayed_count,
            llm_count=llm_count,
            outcomes=outcomes,
        )
