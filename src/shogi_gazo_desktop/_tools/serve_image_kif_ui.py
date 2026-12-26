from __future__ import annotations

import base64
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


REPO_ROOT = find_repo_root()
src_path = str(REPO_ROOT / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from shogi_gazo_desktop.export import ExportError, export_kif, export_sfen  # noqa: E402
from shogi_gazo_desktop.models import HAND_PIECES, RecognitionOptions, RecognitionResult, empty_hands  # noqa: E402
from shogi_gazo_desktop.paths import (  # noqa: E402
    BUNDLED_MODEL_PATHS_BY_TARGET_HINT,
    DEFAULT_KIF_UI_MODEL_PATH,
    DEFAULT_LABELS_DIR,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_SCREENSHOTS_DIR,
)
from shogi_gazo_desktop.recognition import recognize_image  # noqa: E402


MAX_UPLOAD_BYTES = 35 * 1024 * 1024
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MIME_SUFFIX = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}
TARGET_HINTS = {
    "": "",
    "将棋ウォーズ_一文字": "将棋ウォーズ_一文字",
    "将棋ウォーズ_二文字": "将棋ウォーズ_二文字",
    "将棋クエスト_一文字駒": "将棋クエスト_一文字駒",
    "将棋クエスト_クラシック二文字駒": "将棋クエスト_クラシック二文字駒",
    "ぴよ将棋_ひよこ駒": "ぴよ将棋_ひよこ駒",
    "ぴよ将棋_一文字駒": "ぴよ将棋_一文字駒",
    "ぴよ将棋_二文字駒": "ぴよ将棋_二文字駒",
}
BOARD_PIECES = ("OU", "HI", "KA", "KI", "GI", "KE", "KY", "FU", "RY", "UM", "NG", "NK", "NY", "TO")
BOARD_VALUES = {"empty", "unknown"} | {
    f"{color}:{piece}"
    for color in ("black", "white")
    for piece in BOARD_PIECES
}


@dataclass(frozen=True)
class KifUiConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    out_dir: Path = DEFAULT_OUTPUTS_DIR / "kif_ui"
    model_path: Path | None = None
    screenshots_dir: Path = DEFAULT_SCREENSHOTS_DIR
    labels_dir: Path = DEFAULT_LABELS_DIR
    calibration_dir: Path | None = None
    include_hands: bool = True
    train_if_missing: bool = True


def decode_data_url(data_url: str) -> tuple[bytes, str]:
    header, separator, encoded = data_url.partition(",")
    if separator != "," or not header.startswith("data:") or ";base64" not in header:
        raise ValueError("image payload must be a base64 data URL")
    mime = header[5:].split(";", 1)[0].strip().lower()
    if mime not in MIME_SUFFIX:
        raise ValueError(f"unsupported image type: {mime or 'unknown'}")
    try:
        data = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("image payload is not valid base64") from exc
    if not data:
        raise ValueError("image payload is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"image payload is too large: {len(data)} bytes")
    return data, mime


def safe_upload_name(filename: str, mime: str, target_hint: str = "") -> str:
    raw_name = Path(filename or "image").name
    raw_suffix = Path(raw_name).suffix.lower()
    suffix = raw_suffix if raw_suffix in ALLOWED_SUFFIXES else MIME_SUFFIX.get(mime, ".png")
    stem = Path(raw_name).stem
    prefix = TARGET_HINTS.get(target_hint, "")
    stem = f"{prefix}_{stem}" if prefix and prefix not in stem else stem
    stem = re.sub(r"[^\w._-]+", "_", stem, flags=re.UNICODE).strip("._-") or "image"
    stem = stem[:72]
    return f"{int(time.time())}_{uuid.uuid4().hex[:8]}_{stem}{suffix}"


def prepare_image_for_recognition(image_path: Path) -> Path:
    with Image.open(image_path) as image:
        width, height = image.size
        scale = max(1, int(max(900 / max(1, width), 1600 / max(1, height)) + 0.9999))
        scale = min(scale, 4)
        if scale <= 1:
            return image_path
        resized = image.convert("RGB").resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    upscaled = image_path.with_name(f"{image_path.stem}_upscaled{image_path.suffix}")
    resized.save(upscaled)
    return upscaled


def model_path_for_target_hint(config: KifUiConfig, target_hint: str) -> Path:
    if config.model_path is not None:
        return config.model_path
    return BUNDLED_MODEL_PATHS_BY_TARGET_HINT.get(target_hint, DEFAULT_KIF_UI_MODEL_PATH)


def export_payload(result: RecognitionResult, side_to_move: str) -> dict[str, str]:
    payload = {"kif": "", "sfen": "", "error": ""}
    try:
        payload["kif"] = export_kif(result, side_to_move=side_to_move)
        payload["sfen"] = export_sfen(result, side_to_move=side_to_move)
    except (ExportError, ValueError) as exc:
        payload["error"] = str(exc)
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
    return payload


def candidate_identity(candidate: dict[str, Any]) -> str:
    color = candidate.get("color")
    piece = candidate.get("piece")
    if color and piece:
        return f"{color}:{piece}"
    return str(candidate.get("identity") or candidate.get("value") or "none")


def compact_cells(raw_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for cell in raw_cells:
        candidates = []
        for candidate in (cell.get("candidates") or [])[:8]:
            if not isinstance(candidate, dict):
                continue
            candidates.append(
                {
                    "identity": candidate_identity(candidate),
                    "score": candidate.get("score", candidate.get("confidence")),
                    "source": candidate.get("source"),
                }
            )
        if cell.get("state") == "piece" and cell.get("color") and cell.get("piece"):
            identity = f"{cell.get('color')}:{cell.get('piece')}"
        else:
            identity = str(cell.get("state") or "unknown")
        cells.append(
            {
                "row": cell.get("row"),
                "col": cell.get("col"),
                "square": cell.get("square"),
                "state": cell.get("state"),
                "color": cell.get("color"),
                "piece": cell.get("piece"),
                "identity": identity,
                "confidence": cell.get("confidence"),
                "bboxRatio": cell.get("bbox_ratio"),
                "postprocessReason": cell.get("postprocess_reason"),
                "postprocessHistory": cell.get("postprocess_history") or [],
                "candidates": candidates,
            }
        )
    return cells


def compact_rect(rect: Any) -> list[float] | None:
    if not isinstance(rect, list | tuple) or len(rect) != 4:
        return None
    try:
        return [float(value) for value in rect]
    except (TypeError, ValueError):
        return None


def compact_hand_candidates(candidates: Any) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    if not isinstance(candidates, list):
        return compact
    for candidate in candidates[:8]:
        if not isinstance(candidate, dict):
            continue
        compact.append(
            {
                "identity": candidate_identity(candidate),
                "score": candidate.get("score", candidate.get("confidence")),
                "source": candidate.get("source"),
            }
        )
    return compact


def compact_hand_recognition(raw: dict[str, Any]) -> dict[str, Any]:
    hand_report = raw.get("hand_recognition") or {}
    if not isinstance(hand_report, dict):
        return {}
    areas = []
    for index, area in enumerate(hand_report.get("areas") or []):
        if not isinstance(area, dict):
            continue
        rect = compact_rect(area.get("rect"))
        if not rect:
            continue
        areas.append(
            {
                "id": f"area-{index}",
                "owner": area.get("owner"),
                "side": area.get("side"),
                "rect": rect,
                "confidence": area.get("confidence"),
                "evidence": area.get("evidence"),
            }
        )
    pieces = []
    for index, piece in enumerate(hand_report.get("pieces") or []):
        if not isinstance(piece, dict):
            continue
        rects = [rect for rect in (compact_rect(item) for item in piece.get("rects") or []) if rect]
        candidate_sets = []
        for set_index, candidate_set in enumerate(piece.get("candidate_sets") or []):
            if not isinstance(candidate_set, dict):
                continue
            rect = compact_rect(candidate_set.get("rect"))
            candidate_sets.append(
                {
                    "id": f"hand-{index}-candidates-{set_index}",
                    "rect": rect,
                    "candidates": compact_hand_candidates(candidate_set.get("candidates")),
                }
            )
        digits = []
        for digit_index, digit in enumerate(piece.get("digits") or []):
            if not isinstance(digit, dict):
                continue
            rect = compact_rect(digit.get("rect"))
            digits.append(
                {
                    "id": f"hand-{index}-digit-{digit_index}",
                    "rect": rect,
                    "digit": digit.get("digit"),
                    "confidence": digit.get("confidence"),
                }
            )
        pieces.append(
            {
                "id": f"hand-{index}",
                "owner": piece.get("owner"),
                "piece": piece.get("piece"),
                "identity": f"{piece.get('owner')}:{piece.get('piece')}" if piece.get("owner") and piece.get("piece") else "unknown",
                "count": piece.get("count"),
                "countSource": piece.get("count_source"),
                "confidence": piece.get("confidence"),
                "rects": rects,
                "digits": digits,
                "candidateSets": candidate_sets,
                "ambiguous": bool(piece.get("ambiguous")),
            }
        )
    unknown = []
    for index, item in enumerate(hand_report.get("unknown") or []):
        if not isinstance(item, dict):
            continue
        rect = compact_rect(item.get("rect"))
        unknown.append(
            {
                "id": f"unknown-hand-{index}",
                "owner": item.get("owner"),
                "rect": rect,
                "candidates": compact_hand_candidates(item.get("candidates")),
            }
        )
    return {
        "hands": hand_report.get("hands") or {},
        "targetFamily": hand_report.get("target_family"),
        "areas": areas,
        "pieces": pieces,
        "unknown": unknown,
        "ownerFlip": hand_report.get("owner_flip") or {},
        "inventorySanitization": hand_report.get("inventory_sanitization") or {},
        "inventoryCompletion": hand_report.get("inventory_completion") or {},
    }


def response_from_result(result: RecognitionResult, side_to_move: str, elapsed_seconds: float) -> dict[str, Any]:
    raw = result.raw_report or {}
    export = export_payload(result, side_to_move)
    return {
        "ok": True,
        "image": result.image,
        "outputPath": result.output_path,
        "reportPath": str(Path(result.output_path).with_name("piece_report.json")) if result.output_path else "",
        "needsReview": result.needs_review,
        "reviewReasons": result.review_reasons,
        "board": result.board,
        "hands": result.hands,
        "confidence": result.confidence,
        "grid": raw.get("grid") or {},
        "cells": compact_cells(raw.get("cells") or []),
        "handRecognition": compact_hand_recognition(raw),
        "summary": raw.get("summary") or {},
        "timing": raw.get("timing") or {},
        "elapsedSeconds": round(elapsed_seconds, 3),
        "export": export,
    }


def recognize_upload(payload: dict[str, Any], config: KifUiConfig) -> dict[str, Any]:
    data, mime = decode_data_url(str(payload.get("dataUrl") or ""))
    filename = str(payload.get("filename") or "image")
    side_to_move = str(payload.get("sideToMove") or "black")
    if side_to_move not in {"black", "white"}:
        raise ValueError("sideToMove must be black or white")
    include_hands = bool(payload.get("includeHands", config.include_hands))
    target_hint = str(payload.get("targetHint") or "")
    if target_hint not in TARGET_HINTS:
        raise ValueError("unsupported targetHint")

    upload_dir = config.out_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_path = upload_dir / safe_upload_name(filename, mime, target_hint)
    image_path.write_bytes(data)
    recognition_image_path = prepare_image_for_recognition(image_path)

    options = RecognitionOptions(
        model_path=model_path_for_target_hint(config, target_hint),
        screenshots_dir=config.screenshots_dir,
        labels_dir=config.labels_dir,
        calibration_dir=config.calibration_dir or config.screenshots_dir,
        include_hands=include_hands,
        train_if_missing=config.train_if_missing,
        out_dir=config.out_dir / "runs",
    )
    start = time.perf_counter()
    result = recognize_image(recognition_image_path, options)
    return response_from_result(result, side_to_move, time.perf_counter() - start)


def normalize_board_payload(board_payload: Any) -> list[list[str]]:
    if not isinstance(board_payload, list) or len(board_payload) != 9:
        raise ValueError("board must be a 9x9 array")
    board: list[list[str]] = []
    for row in board_payload:
        if not isinstance(row, list) or len(row) != 9:
            raise ValueError("board must be a 9x9 array")
        normalized_row = []
        for cell in row:
            value = str(cell or "empty")
            if value not in BOARD_VALUES:
                raise ValueError(f"unsupported board cell: {value}")
            normalized_row.append(value)
        board.append(normalized_row)
    return board


def normalize_hands_payload(hands_payload: Any) -> dict[str, dict[str, int]]:
    hands = empty_hands()
    if hands_payload is None:
        return hands
    if not isinstance(hands_payload, dict):
        raise ValueError("hands must be an object")
    for color in ("black", "white"):
        raw_counts = hands_payload.get(color) or {}
        if not isinstance(raw_counts, dict):
            raise ValueError(f"hands.{color} must be an object")
        for piece in HAND_PIECES:
            try:
                count = int(raw_counts.get(piece, 0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid hand count: {color}:{piece}") from exc
            if count < 0:
                raise ValueError(f"negative hand count: {color}:{piece}")
            hands[color][piece] = count
    return hands


def export_edited_position(payload: dict[str, Any]) -> dict[str, Any]:
    side_to_move = str(payload.get("sideToMove") or "black")
    if side_to_move not in {"black", "white"}:
        raise ValueError("sideToMove must be black or white")
    result = RecognitionResult(
        image=str(payload.get("image") or ""),
        board=normalize_board_payload(payload.get("board")),
        hands=normalize_hands_payload(payload.get("hands")),
        confidence=[],
        raw_report={},
    )
    return {"ok": True, "export": export_payload(result, side_to_move)}


def json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def make_handler(config: KifUiConfig) -> type[BaseHTTPRequestHandler]:
    class KifUiHandler(BaseHTTPRequestHandler):
        server_version = "ShogiGazoKifUI/1.0"

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self.send_html(HTML)
                return
            if self.path == "/api/health":
                self.send_json({"ok": True})
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path not in {"/api/recognize", "/api/export"}:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0:
                    raise ValueError("empty request body")
                if length > MAX_UPLOAD_BYTES * 2:
                    raise ValueError("request body is too large")
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                if self.path == "/api/recognize":
                    self.send_json(recognize_upload(payload, config))
                else:
                    self.send_json(export_edited_position(payload))
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)

        def send_html(self, text: str) -> None:
            data = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, data: dict[str, Any], status: int = 200) -> None:
            raw = json_bytes(data)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), format % args))

    return KifUiHandler


def serve_kif_ui(config: KifUiConfig) -> None:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((config.host, config.port), make_handler(config))
    url = f"http://{config.host}:{server.server_port}/"
    print(f"Shogi KIF UI: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


HTML = Path(__file__).with_name("kif_ui.html").read_text(encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Start a local browser UI for image recognition and KIF export.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUTS_DIR / "kif_ui")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--screenshots-dir", type=Path, default=DEFAULT_SCREENSHOTS_DIR)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--no-hands", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()
    serve_kif_ui(
        KifUiConfig(
            host=args.host,
            port=args.port,
            out_dir=args.out,
            model_path=args.model,
            screenshots_dir=args.screenshots_dir,
            labels_dir=args.labels,
            calibration_dir=args.calibration_dir,
            include_hands=not args.no_hands,
            train_if_missing=not args.no_train,
        )
    )


if __name__ == "__main__":
    main()
