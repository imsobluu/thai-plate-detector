"""Validate repository Markdown documentation, links, Hugging Face model card, and checksums.

Checks performed:
1. Internal Markdown links and fragment anchors across all repository ``*.md`` files,
   plus offline verification of GitHub/HF ``main`` self-links.
2. Hugging Face model card compliance for ``docs/MODEL_CARD.md``: valid YAML frontmatter,
   ``onnx`` tag, all 12 exports in ``model-index`` with valid ``benchmarks/results/`` sources,
   optional/required ``huggingface_hub.ModelCard`` validation, zero relative file paths,
   and direct HF ``resolve/main/models/<export>.onnx`` download URLs for all 12 exports.
3. Repository doc invariants: no YAML frontmatter in ``README.md``, ``CLAUDE.md`` preserved,
   zero LH / ``vrp-lh`` references, and zero leaked personal paths or credentials.
4. Optional (enabled in CI via ``--check-checksums``): 1:1 ``SHA256SUMS`` verification
   against all 12 shipped ``models/*.onnx`` files.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

REPO_SLUG = "imsobluu/thai-plate-detector"
GITHUB_BLOB_PREFIX = f"https://github.com/{REPO_SLUG}/blob/main/"
GITHUB_TREE_PREFIX = f"https://github.com/{REPO_SLUG}/tree/main/"
GITHUB_RAW_PREFIX = f"https://raw.githubusercontent.com/{REPO_SLUG}/main/"
HF_RESOLVE_PREFIX = f"https://huggingface.co/{REPO_SLUG}/resolve/main/"

EXPECTED_EXPORTS: tuple[str, ...] = (
    "plate-320-int8",
    "plate-320-fp32",
    "plate-256-int8",
    "plate-256-fp32",
    "vrp-256-int8",
    "vrp-256-fp32",
    "vrp-320-int8",
    "vrp-320-fp32",
    "vrp-480-int8",
    "vrp-480-fp32",
    "vrp-640-int8",
    "vrp-640-fp32",
)

IGNORED_DIRS = {".git", ".venv", ".ruff_cache", "__pycache__", "data", "runs", ".cache"}

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
HTML_ANCHOR_RE = re.compile(r"""<a\s+[^>]*\b(?:id|name)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
INLINE_CODE_RE = re.compile(r"`[^`]*`")
LH_FORBIDDEN_RE = re.compile(r"\bvrp-lh\b|\blh\b", re.IGNORECASE)
PRIVATE_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)"
)
SECRET_RE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|hf_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY)"
)


def strip_frontmatter(text: str) -> tuple[str | None, str, int]:
    """Return ``(frontmatter_yaml, body, body_start_line)``."""
    if not text.startswith("---\n"):
        return None, text, 1
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        return None, text, 1
    fm = text[4:end_idx]
    body_offset = end_idx + len("\n---\n")
    body_start_line = text[:body_offset].count("\n") + 1
    return fm, text[body_offset:], body_start_line


def iter_non_code_lines(text: str, start_line: int = 1) -> list[tuple[int, str]]:
    """Return ``(line_number, line_text)`` skipping fenced code blocks."""
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(text.splitlines(), start=start_line):
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                in_fence = False
                continue
        if not in_fence:
            out.append((idx, line))
    return out


def github_slug(heading_text: str) -> str:
    """Compute a GitHub-flavored Markdown heading anchor slug."""
    text = re.sub(r"\s+#+\s*$", "", heading_text.strip())
    # Replace inline links [label](url) with label
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # Remove inline code backticks and HTML tags
    text = text.replace("`", "")
    text = re.sub(r"<[^>]+>", "", text)
    # Remove emphasis markers
    text = text.replace("**", "").replace("__", "").replace("*", "")
    text = text.strip().lower()
    # Keep letters, digits, underscores, spaces, and ASCII hyphens
    chars: list[str] = []
    for ch in text:
        if ch.isalnum() or ch in (" ", "-", "_"):
            chars.append(ch)
    return "".join(chars).replace(" ", "-")


def collect_anchors(text: str) -> set[str]:
    """Collect all heading slugs and explicit HTML ``id``/``name`` anchors."""
    _, body, start_line = strip_frontmatter(text)
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for _, line in iter_non_code_lines(body, start_line):
        for match in HTML_ANCHOR_RE.finditer(line):
            anchors.add(match.group(1))
        hm = HEADING_RE.match(line)
        if hm:
            base = github_slug(hm.group(2))
            if not base:
                continue
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            anchors.add(base if seen == 0 else f"{base}-{seen}")
    return anchors


def extract_links_from_line(line: str) -> list[tuple[bool, str]]:
    """Extract ``(is_image, target_url)`` pairs from one Markdown line.

    Skips inline code spans and handles nested brackets (such as badge images
    wrapped in links: ``[![alt](img)](href)``) and balanced parentheses inside URLs.
    """
    # Mask inline code spans with spaces of equal length so indices stay valid
    masked = INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), line)
    links: list[tuple[bool, str]] = []
    i = 0
    n = len(masked)

    def scan_target(pos: int) -> tuple[str, int] | None:
        if pos >= n or masked[pos] != "(":
            return None
        j = pos + 1
        while j < n and masked[j].isspace():
            j += 1
        if j < n and masked[j] == "<":
            end_angle = masked.find(">", j + 1)
            if end_angle == -1:
                return None
            target = masked[j + 1 : end_angle].strip()
            close_paren = masked.find(")", end_angle + 1)
            if close_paren == -1:
                return None
            return target, close_paren + 1
        depth = 1
        start = j
        while j < n and depth > 0:
            ch = masked[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            return None
        raw = masked[start:j].strip()
        # Strip optional title: url "title" or url 'title'
        if raw:
            parts = raw.split(None, 1)
            target = parts[0]
        else:
            target = ""
        return target, j + 1

    while i < n:
        ch = masked[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        is_image = ch == "!" and i + 1 < n and masked[i + 1] == "["
        if ch == "[" or is_image:
            bracket_start = i + 1 if is_image else i
            depth = 0
            j = bracket_start
            while j < n:
                c = masked[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "[":
                    depth += 1
                elif c == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth == 0 and j + 1 < n and masked[j + 1] == "(":
                # Also extract nested image/link inside the label (e.g. badge [![alt](img)](href))
                inner = masked[bracket_start + 1 : j]
                if "](" in inner:
                    links.extend(extract_links_from_line(inner))
                res = scan_target(j + 1)
                if res is not None:
                    target, next_i = res
                    if target:
                        links.append((is_image, target))
                    i = next_i
                    continue
        i += 1
    return links


def discover_markdown_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        if any(part in IGNORED_DIRS for part in path.relative_to(root).parts):
            continue
        files.append(path)
    return files


def validate_links(root: Path, md_files: list[Path]) -> list[str]:
    errors: list[str] = []
    anchors_by_file: dict[Path, set[str]] = {
        p.resolve(): collect_anchors(p.read_text(encoding="utf-8")) for p in md_files
    }

    def check_local_target(src_rel: str, line_no: int, target_path: Path, frag: str) -> None:
        resolved = target_path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            errors.append(f"{src_rel}:{line_no}: link escapes repository root: {target_path}")
            return
        if not resolved.exists():
            rel_missing = resolved.relative_to(root)
            errors.append(f"{src_rel}:{line_no}: broken link target '{rel_missing}'")
            return
        if frag and resolved.is_file() and resolved.suffix.lower() == ".md":
            target_anchors = anchors_by_file.get(resolved)
            if target_anchors is None:
                target_anchors = collect_anchors(resolved.read_text(encoding="utf-8"))
                anchors_by_file[resolved] = target_anchors
            if frag not in target_anchors:
                rel_target = resolved.relative_to(root)
                errors.append(
                    f"{src_rel}:{line_no}: missing anchor '#{frag}' in '{rel_target}'"
                )

    for md_path in md_files:
        rel = md_path.relative_to(root).as_posix()
        is_model_card = rel == "docs/MODEL_CARD.md"
        text = md_path.read_text(encoding="utf-8")
        _, body, start_line = strip_frontmatter(text)
        own_anchors = anchors_by_file[md_path.resolve()]

        for line_no, line in iter_non_code_lines(body, start_line):
            for _, raw_target in extract_links_from_line(line):
                if raw_target.startswith("mailto:"):
                    continue
                if raw_target.startswith("http://"):
                    errors.append(f"{rel}:{line_no}: non-HTTPS URL '{raw_target}'")
                    continue
                if raw_target.startswith("https://"):
                    # Validate repo-internal main-branch absolute URLs offline
                    for prefix in (
                        GITHUB_BLOB_PREFIX,
                        GITHUB_TREE_PREFIX,
                        GITHUB_RAW_PREFIX,
                        HF_RESOLVE_PREFIX,
                    ):
                        if raw_target.startswith(prefix):
                            rest = raw_target[len(prefix) :]
                            path_part, _, frag = rest.partition("#")
                            path_part = unquote(path_part.split("?", 1)[0]).rstrip("/")
                            if path_part:
                                check_local_target(rel, line_no, root / path_part, unquote(frag))
                            break
                    continue

                # Relative or same-doc anchor link
                path_part, has_hash, frag = raw_target.partition("#")
                path_part = unquote(path_part.split("?", 1)[0])
                frag = unquote(frag)

                if not path_part and has_hash:
                    if frag not in own_anchors:
                        errors.append(f"{rel}:{line_no}: missing local anchor '#{frag}'")
                    continue

                if is_model_card:
                    errors.append(
                        f"{rel}:{line_no}: relative path '{raw_target}' forbidden in docs/MODEL_CARD.md"
                    )
                    continue

                check_local_target(rel, line_no, md_path.parent / path_part, frag)

    return errors


def validate_model_card(root: Path, *, require_hf: bool) -> list[str]:
    errors: list[str] = []
    card_path = root / "docs" / "MODEL_CARD.md"
    if not card_path.is_file():
        return ["Missing docs/MODEL_CARD.md"]

    text = card_path.read_text(encoding="utf-8")
    fm_raw, body, _ = strip_frontmatter(text)
    if fm_raw is None:
        return ["docs/MODEL_CARD.md: missing or unclosed YAML frontmatter"]

    try:
        data: Any = yaml.safe_load(fm_raw)
    except yaml.YAMLError as exc:
        return [f"docs/MODEL_CARD.md: invalid YAML frontmatter: {exc}"]

    if not isinstance(data, dict):
        return ["docs/MODEL_CARD.md: YAML frontmatter must be a mapping"]

    if data.get("license") != "agpl-3.0":
        errors.append("docs/MODEL_CARD.md: frontmatter 'license' must be 'agpl-3.0'")
    if data.get("pipeline_tag") != "object-detection":
        errors.append("docs/MODEL_CARD.md: frontmatter 'pipeline_tag' must be 'object-detection'")
    if data.get("library_name") != "onnx":
        errors.append("docs/MODEL_CARD.md: frontmatter 'library_name' must be 'onnx'")

    tags = data.get("tags")
    if not isinstance(tags, list) or "onnx" not in tags:
        errors.append("docs/MODEL_CARD.md: frontmatter 'tags' must include 'onnx'")

    model_index = data.get("model-index")
    if not isinstance(model_index, list):
        errors.append("docs/MODEL_CARD.md: frontmatter missing 'model-index' list")
    else:
        names = [entry.get("name") for entry in model_index if isinstance(entry, dict)]
        if tuple(names) != EXPECTED_EXPORTS:
            errors.append(
                f"docs/MODEL_CARD.md: model-index exports {names!r} != expected {list(EXPECTED_EXPORTS)!r}"
            )
        for entry in model_index:
            name = entry.get("name", "<unknown>")
            results = entry.get("results")
            if not isinstance(results, list) or not results:
                errors.append(f"docs/MODEL_CARD.md: model-index[{name}] has empty results")
                continue
            for res in results:
                metrics = res.get("metrics")
                if not isinstance(metrics, list) or not metrics:
                    errors.append(f"docs/MODEL_CARD.md: model-index[{name}] result missing metrics")
                else:
                    for metric in metrics:
                        val = metric.get("value")
                        if not isinstance(val, (int, float)) or not math.isfinite(val):
                            errors.append(
                                f"docs/MODEL_CARD.md: model-index[{name}] non-finite metric {metric!r}"
                            )
                source = res.get("source")
                if not isinstance(source, dict):
                    errors.append(f"docs/MODEL_CARD.md: model-index[{name}] missing source")
                    continue
                src_url = source.get("url", "")
                if not src_url.startswith(GITHUB_BLOB_PREFIX + "benchmarks/results/"):
                    errors.append(
                        f"docs/MODEL_CARD.md: model-index[{name}] unexpected source URL '{src_url}'"
                    )
                else:
                    rel_src = src_url[len(GITHUB_BLOB_PREFIX) :]
                    if not (root / rel_src).is_file():
                        errors.append(
                            f"docs/MODEL_CARD.md: model-index[{name}] missing source file '{rel_src}'"
                        )

    # Confirm all 12 exports have direct Hugging Face resolve/main download links
    for export_name in EXPECTED_EXPORTS:
        download_url = f"{HF_RESOLVE_PREFIX}models/{export_name}.onnx"
        if download_url not in body:
            errors.append(
                f"docs/MODEL_CARD.md: missing direct HF download URL '{download_url}'"
            )

    # Validate with huggingface_hub.ModelCard if available (or required)
    try:
        from huggingface_hub import ModelCard
    except ImportError:
        if require_hf:
            errors.append(
                "huggingface_hub is required (--require-hf) to validate docs/MODEL_CARD.md"
            )
    else:
        try:
            card = ModelCard.load(str(card_path))
            card.validate()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"docs/MODEL_CARD.md: huggingface_hub.ModelCard validation failed: {exc}")

    return errors


def validate_repo_invariants(root: Path, md_files: list[Path]) -> list[str]:
    errors: list[str] = []

    readme_path = root / "README.md"
    if not readme_path.is_file():
        errors.append("Missing README.md")
    else:
        readme_text = readme_path.read_text(encoding="utf-8")
        if readme_text.startswith("---\n"):
            errors.append("README.md must not contain YAML frontmatter")

    claude_path = root / "CLAUDE.md"
    if not claude_path.is_file():
        errors.append("Missing CLAUDE.md (must be preserved)")
    elif claude_path.read_text(encoding="utf-8").strip() != "@AGENTS.md":
        errors.append("CLAUDE.md must preserve '@AGENTS.md'")

    # Confirm vrp-lh.json is not present anywhere under benchmarks/
    for candidate in (
        root / "benchmarks" / "vrp-lh.json",
        root / "benchmarks" / "results" / "vrp-lh.json",
        root / "benchmarks" / "historical" / "vrp-lh.json",
    ):
        if candidate.exists():
            errors.append(f"Forbidden removed artifact still present: {candidate.relative_to(root)}")

    for md_path in md_files:
        rel = md_path.relative_to(root).as_posix()
        text = md_path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if LH_FORBIDDEN_RE.search(line):
                errors.append(f"{rel}:{line_no}: forbidden LH / vrp-lh reference in public docs")
            if PRIVATE_PATH_RE.search(line):
                errors.append(f"{rel}:{line_no}: private local home path detected")
            if SECRET_RE.search(line):
                errors.append(f"{rel}:{line_no}: potential credential or private key detected")

    return errors


def validate_checksums(root: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = root / "SHA256SUMS"
    if not manifest_path.is_file():
        return ["Missing SHA256SUMS"]

    manifest: dict[str, str] = {}
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            errors.append(f"SHA256SUMS:{line_no}: malformed entry {raw!r}")
            continue
        digest, rel = parts
        if rel in manifest:
            errors.append(f"SHA256SUMS:{line_no}: duplicate entry for '{rel}'")
        manifest[rel] = digest

    expected_files = {f"models/{name}.onnx" for name in EXPECTED_EXPORTS}
    actual_onnx = {
        p.relative_to(root).as_posix() for p in (root / "models").glob("*.onnx")
    }
    if set(manifest) != expected_files:
        errors.append(
            f"SHA256SUMS entries mismatch expected 12 exports: "
            f"missing={sorted(expected_files - set(manifest))}, "
            f"extra={sorted(set(manifest) - expected_files)}"
        )
    if actual_onnx != expected_files:
        errors.append(
            f"models/*.onnx files mismatch expected 12 exports: "
            f"missing={sorted(expected_files - actual_onnx)}, "
            f"extra={sorted(actual_onnx - expected_files)}"
        )

    for rel, expected_digest in sorted(manifest.items()):
        path = root / rel
        if not path.is_file():
            errors.append(f"SHA256SUMS: missing file '{rel}'")
            continue
        actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            errors.append(
                f"SHA256SUMS: digest mismatch for '{rel}' "
                f"(actual {actual_digest[:12]} != expected {expected_digest[:12]})"
            )

    return errors


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--require-hf",
        action="store_true",
        help="Fail if huggingface_hub is not installed for ModelCard validation.",
    )
    parser.add_argument(
        "--check-checksums",
        action="store_true",
        help="Verify all 12 models/*.onnx digests against SHA256SUMS.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    md_files = discover_markdown_files(root)
    errors: list[str] = []
    errors.extend(validate_repo_invariants(root, md_files))
    errors.extend(validate_model_card(root, require_hf=args.require_hf))
    errors.extend(validate_links(root, md_files))
    if args.check_checksums:
        errors.extend(validate_checksums(root))

    if errors:
        sys.stderr.write(f"Documentation validation failed ({len(errors)} issue(s)):\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    checked = f"{len(md_files)} Markdown files"
    if args.check_checksums:
        checked += " and 12 ONNX checksums"
    print(f"OK: validated {checked}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
