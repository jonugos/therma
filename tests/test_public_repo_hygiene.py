"""Public repository hygiene tests for THERMA v1.0.0: zero personal/affiliation PII, zero forbidden tokens, and strict ASCII typography."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCAN_EXTENSIONS = {".py", ".md", ".html", ".toml", ".bat", ".txt", ".yml", ".yaml"}
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "data", "dist_pages"}

FORBIDDEN_TOKENS = [
    "icaro",
    "friesa",
    "artic",
    "pyra_pt",
    "pyra-calor",
    "thermoshield",
    "criovigia",
    "icrm",
    "70246",
    "jonugos@gmail.com",
    "joaorocgomes@gmail.com",
    "jonugos@hotmail.com",
    "916 718 897",
    "916718897",
    "FMUP",
    "LMU",
    "Carlos Miguel",
    "Magalhaes",
    "Magalhães",
    "Unidade de Saude Publica",
    "Unidade de Saúde Pública",
    "C:\\Users\\jonug",
    "C:/Users/jonug",
    "Users\\jonug",
    "Users/jonug",
    "ulsts-dynamic",
]

FORBIDDEN_CHARS = {
    "\u2013": "EN_DASH (U+2013)",
    "\u2014": "EM_DASH (U+2014)",
    "\u00b7": "MIDDLE_DOT (U+00B7)",
}


def _iter_repo_text_payloads():
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in p.parts):
            continue
        if p.name == "test_public_repo_hygiene.py":
            continue
        if p.suffix.lower() in SCAN_EXTENSIONS or p.name == "LICENSE":
            yield p, p.read_text(encoding="utf-8", errors="ignore")
        elif p.suffix.lower() == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8"))
            parts = []
            for cell in nb.get("cells", []):
                parts.append("".join(cell.get("source", [])))
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "stream":
                        parts.append("".join(out.get("text", [])))
            yield p, "\n".join(parts)


def test_zero_forbidden_tokens():
    violations = []
    for p, txt in _iter_repo_text_payloads():
        low = txt.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok == "artic":
                if re.search(r"\bartic\b", low):
                    violations.append(f"{p.relative_to(ROOT)} contains forbidden token: {tok}")
            elif tok.lower() in low:
                violations.append(f"{p.relative_to(ROOT)} contains forbidden token: {tok}")
    assert not violations, "Privacy/branding violations found:\n" + "\n".join(violations)


def test_strict_ascii_dashes_and_decimals():
    violations = []
    for p, txt in _iter_repo_text_payloads():
        for ch, label in FORBIDDEN_CHARS.items():
            if ch in txt:
                violations.append(f"{p.relative_to(ROOT)} contains forbidden char: {label}")
    assert not violations, "Typography violations found:\n" + "\n".join(violations)


def test_author_signature_present():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "João Rocha Gomes" in readme
    assert "João Rocha Gomes" in lic
