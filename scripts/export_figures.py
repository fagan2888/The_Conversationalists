"""Export stored static figures from executed Jupyter notebooks."""

import argparse
import base64
import binascii
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zlib


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
SVG_DOCTYPE = re.compile(
    r'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1\.1//EN"\s+'
    r'"http://www\.w3\.org/Graphics/SVG/1\.1/DTD/svg11\.dtd"\s*>'
)
MIME_TYPES = {"image/png": "png", "image/svg+xml": "svg"}
NON_STATIC_SVG = {
    "animate", "animateMotion", "animateTransform", "discard", "foreignObject",
    "script", "set",
}


def filename_part(value):
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip(".-")
    if safe == value and 0 < len(safe) <= 64:
        return safe
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{safe[:51] or 'item'}-{digest}"


def mime_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return "".join(value)
    raise ValueError("Image MIME data must be text or a list of text lines.")


def png_bytes(value):
    try:
        content = base64.b64decode("".join(mime_text(value).split()), validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Invalid PNG Base64 encoding.") from error

    if not content.startswith(PNG_SIGNATURE):
        raise ValueError("Missing PNG signature.")
    position = len(PNG_SIGNATURE)
    data_seen = False
    while position + 12 <= len(content):
        length, tag = struct.unpack_from(">I4s", content, position)
        end = position + 8 + length
        if end + 4 > len(content):
            break
        crc = struct.unpack_from(">I", content, end)[0]
        if zlib.crc32(memoryview(content)[position + 4:end]) != crc:
            raise ValueError("Invalid PNG chunk checksum.")
        if position == len(PNG_SIGNATURE):
            if tag != b"IHDR" or length != 13:
                raise ValueError("Missing PNG image header.")
            if not all(struct.unpack_from(">II", content, position + 8)):
                raise ValueError("PNG image has an invalid width or height.")
        data_seen = data_seen or tag == b"IDAT"
        if tag == b"IEND" and length == 0 and data_seen and end + 4 == len(content):
            return content
        position = end + 4

    raise ValueError("Incomplete PNG image.")


def svg_bytes(value):
    # Matplotlib often includes this standard external DTD declaration.
    # Remove it before export, and disallow document-defined entities.
    text = SVG_DOCTYPE.sub("", mime_text(value))
    document = re.sub(r"^\s*<\?xml\s+[^?]*\?>", "", text, count=1)
    if re.search(r"<!DOCTYPE|<!ENTITY|<\?", document, flags=re.IGNORECASE):
        raise ValueError("SVG contains a document type, entity, or processing instruction.")

    root = ET.fromstring(document)
    if root.tag != SVG_NAMESPACE + "svg":
        raise ValueError("Missing SVG root element.")

    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in NON_STATIC_SVG:
            raise ValueError("SVG contains script, animation, or embedded markup.")
        css_values = list(element.attrib.values())
        if tag == "style":
            css_values.append("".join(element.itertext()))
        for css in css_values:
            if re.search(r"@import|expression\s*\(", css, re.IGNORECASE):
                raise ValueError("SVG contains an external or executable style.")
            urls = re.findall(r"url\(\s*([^)]*?)\s*\)", css, re.IGNORECASE)
            if any(not url.strip("'\"").startswith("#") for url in urls):
                raise ValueError("SVG contains a nonlocal style URL.")
        for attr, val in element.attrib.items():
            attr = attr.rsplit("}", 1)[-1].lower()
            if attr.startswith("on") or attr == "base":
                raise ValueError("SVG contains an event handler or base URL.")
            if attr in {"href", "src"} and not (
                val.strip().startswith("#")
                or (tag == "image" and val.startswith("data:image/png;base64,"))
            ):
                raise ValueError("SVG contains a nonlocal image or link.")

    return document.encode("utf-8")


def extract_figures(notebook_path):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8-sig"))
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("Expected a Jupyter notebook with a cells array.")

    stem = filename_part(notebook_path.stem)
    for position, cell in enumerate(notebook["cells"], start=1):
        if cell.get("cell_type") != "code":
            continue

        cell_id = cell.get("id") or f"position-{position:04d}"
        prefix = f"{stem}-cell-{filename_part(cell_id)}"
        for index, output in enumerate(cell.get("outputs", []), start=1):
            if output.get("output_type") not in {"display_data", "execute_result"}:
                continue
            for mime, extension in MIME_TYPES.items():
                value = output.get("data", {}).get(mime)
                if value is None:
                    continue
                try:
                    content = png_bytes(value) if extension == "png" else svg_bytes(value)
                except (ValueError, ET.ParseError) as error:
                    where = f"cell {position}, output {index}, {mime}"
                    raise ValueError(f"{where}: {error}") from error
                yield f"{prefix}-output-{index:02d}.{extension}", content


def write_figure(destination, content):
    try:
        with destination.open("xb") as output:
            output.write(content)
    except FileExistsError:
        if destination.read_bytes() != content:
            raise ValueError(f"Refusing to replace a different file: {destination.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Copy stored PNG/SVG outputs from executed notebooks to a local folder. "
            "Review the figures before sharing them."
        ),
    )
    parser.add_argument("notebooks", type=Path, nargs="+", metavar="NOTEBOOK")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        filenames = set()
        for notebook in args.notebooks:
            count = 0
            for name, content in extract_figures(notebook):
                if name.casefold() in filenames:
                    raise ValueError(f"Duplicate figure filename: {name}")
                filenames.add(name.casefold())
                write_figure(args.output_dir / name, content)
                count += 1
            print(f"{notebook.name}: {count} stored PNG/SVG figure file(s).")
    except (AttributeError, OSError, TypeError, ValueError) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1

    return 0 if filenames else 1


if __name__ == "__main__":
    raise SystemExit(main())
