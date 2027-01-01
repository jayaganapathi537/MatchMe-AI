"""Validate public academic documentation/assets without reading private datasets.

Run from the repository root: python tests/validate_submission.py
Uses only the standard library. External URLs are inventoried, not network-fetched.
"""
import json
from pathlib import Path
import re
import struct
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def headings(text):
    seen, result = {}, set()
    for line in text.splitlines():
        match = re.match(r'^#{1,6}\s+(.+?)\s*#*$', line)
        if not match:
            continue
        slug = re.sub(r'[^\w\- ]', '', re.sub(r'<[^>]+>', '', match[1]).lower()).replace(' ', '-')
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        result.add(slug + (f'-{count}' if count else ''))
    return result


def validate():
    errors, external, links = [], set(), 0
    markdown = [ROOT/'README.md', ROOT/'THIRD_PARTY_NOTICES.md', ROOT/'ML_READINESS.md']
    for folder in ['docs', 'config', 'tests']:
        markdown.extend(sorted((ROOT/folder).rglob('*.md')))
    for path in markdown:
        if not path.is_file():
            errors.append(f'Missing Markdown file: {path.relative_to(ROOT)}')
            continue
        text = re.sub(r'```.*?```', '', path.read_text(), flags=re.S)
        for raw in re.findall(r'!?\[[^\]]*\]\(([^\n]+?)\)', text):
            raw = raw.strip().strip('<>')
            parsed = urlsplit(raw)
            if parsed.scheme in ('http', 'https', 'mailto'):
                external.add(raw)
                continue
            if parsed.scheme:
                errors.append(f'Unexpected link scheme in {path.relative_to(ROOT)}')
                continue
            target = (path.parent/unquote(parsed.path)).resolve() if parsed.path else path
            links += 1
            if not target.exists():
                errors.append(f'Broken local link: {path.relative_to(ROOT)} -> {raw}')
            elif parsed.fragment and target.suffix.lower() == '.md' and unquote(parsed.fragment) not in headings(target.read_text()):
                errors.append(f'Unknown heading: {path.relative_to(ROOT)} -> {raw}')
    diagrams = sorted((ROOT/'docs/diagrams').glob('*.dot'))
    if len(diagrams) != 7:
        errors.append('Expected seven editable DOT sources')
    for source in diagrams:
        svg = source.with_suffix('.svg')
        if not svg.is_file():
            errors.append(f'Missing SVG for {source.name}')
            continue
        try:
            tree = ET.fromstring(svg.read_text())
            if not tree.tag.endswith('svg') or not tree.attrib.get('viewBox'):
                errors.append(f'Invalid SVG geometry: {svg.name}')
            for element in tree.iter():
                if element.tag.rsplit('}', 1)[-1] in ('script', 'image', 'foreignObject'):
                    errors.append(f'Unexpected embedded element: {svg.name}')
                for name in ('fill', 'stroke'):
                    if name in element.attrib and element.attrib[name] not in ('white', 'black', 'none', 'transparent'):
                        errors.append(f'Unexpected non-monochrome {name}: {svg.name}')
        except ET.ParseError:
            errors.append(f'Invalid XML: {svg.name}')
    manifest = json.loads((ROOT/'docs/screenshots/manifest.json').read_text())
    shots = manifest['screenshots']
    if len(shots) != 15 or len(set(shots)) != 15:
        errors.append('Expected 15 distinct screenshot files')
    expected = {name: (1600, 1000) for name in shots}
    expected[manifest['palette_export']] = (1080, 1350)
    for name, dimensions in expected.items():
        path = ROOT/'docs/screenshots'/name
        if path.parent != ROOT/'docs/screenshots' or not path.is_file():
            errors.append(f'Invalid screenshot path: {name}')
            continue
        raw = path.read_bytes()
        if raw[:8] != b'\x89PNG\r\n\x1a\n' or struct.unpack('>II', raw[16:24]) != dimensions:
            errors.append(f'Invalid PNG or dimensions: {name}')
        if path.stat().st_size > 2_000_000:
            errors.append(f'Screenshot larger than review limit: {name}')
        pos = 8
        while pos < len(raw):
            length = struct.unpack('>I', raw[pos:pos+4])[0]
            kind = raw[pos+4:pos+8]
            if kind in (b'eXIf', b'tEXt', b'iTXt', b'zTXt'):
                errors.append(f'Unreviewed image metadata: {name}')
            pos += length+12
    result = {'markdown_files': len(markdown), 'local_links_checked': links,
              'external_urls_inventoried': len(external), 'diagram_sources': len(diagrams),
              'screenshots': len(shots), 'palette_export': '1080x1350', 'errors': errors}
    return result, sorted(external)


if __name__ == '__main__':
    report, urls = validate()
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report['errors']))
