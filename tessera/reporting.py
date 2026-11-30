from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import PurePosixPath
import csv
import json
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from PIL import Image, ImageDraw, ImageOps

from .imaging import WorkbenchError, encode_image, measure_font, string

ARCHIVE_TAG = 'tessera-evidence-v1'
MAX_ARCHIVE = 160 * 1024 * 1024
MAX_UNPACKED = 470 * 1024 * 1024
MAX_MEMBERS = 4000
FINGERPRINT = re.compile('^[0-9a-f]{64}$')


def _key_order(rows):
    collected = dict.fromkeys(key for row in rows for key in row)
    return list(collected)


def table_csv(rows):
    keys = _key_order(rows)
    output = StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=keys)
    if keys:
        writer.writeheader()
    for row in rows:
        flat = {}
        for key, value in row.items():
            if isinstance(value, (list, dict)):
                flat[key] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
            elif isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
                flat[key] = "'" + value
            else:
                flat[key] = value
        writer.writerow(flat)
    return output.getvalue().encode('utf-8-sig')


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def _image_extension(filename):
    suffix = PurePosixPath(filename).suffix.lower()
    return suffix if suffix in {'.jpeg', '.jpg', '.png', '.webp'} else '.image'


def _content_summary(snapshot):
    return {'photos': len(snapshot['photos']), 'analyses': len(snapshot['operations']), 'condition_marks': len(snapshot['observations']),
            'cut_tickets': len(snapshot['cuts']), 'emboss_checks': len(snapshot.get('emboss_checks', [])),
            'marks_by_state': dict(Counter(item['status'] for item in snapshot['observations'])),
            'work_by_kind': dict(Counter(item['kind'] for item in snapshot['operations']))}


def make_archive(repo, board, include_originals=True):
    snapshot = repo.archive_snapshot(board)
    output = BytesIO()
    total = 0
    manifest = {'format': ARCHIVE_TAG, 'board_id': board, 'title': snapshot['board']['title'], 'summary': _content_summary(snapshot), 'files': {}}
    with ZipFile(output, 'w', ZIP_DEFLATED, compresslevel=3) as archive:
        def write_file(name, data, purpose):
            nonlocal total
            total += len(data)
            if total > MAX_UNPACKED or len(manifest['files']) >= MAX_MEMBERS - 1:
                raise WorkbenchError('Too much evidence for one portable package. Export individual reports or disable original photos.')
            manifest['files'][name] = {'sha256': sha256(data).hexdigest(), 'bytes': len(data), 'kind': purpose}
            archive.writestr(name, data)

        write_file('board.json', json_bytes(snapshot['board']), 'board')
        for photo in snapshot['photos']:
            location = f'photos/{photo["id"]}'
            write_file(f'{location}/photo.json', json_bytes(photo), 'photo description')
            if include_originals:
                asset = repo.blob(photo['original_sha'])
                write_file(f'{location}/original{_image_extension(photo["filename"])}', asset.read_bytes(), 'original photograph')
        for operation in snapshot['operations']:
            location = f'results/{operation["id"]}'
            data = {key: value for key, value in operation.items() if key != 'data_rows'}
            write_file(f'{location}/result.json', json_bytes(data), 'operation')
            if operation['data_rows']:
                write_file(f'{location}/readings.csv', table_csv(operation['data_rows']), 'result table')
            for item in operation['artifacts']:
                path = repo.blob(item['sha'])
                content = path.read_bytes()
                if sha256(content).hexdigest() != item['sha']:
                    raise WorkbenchError(f'{item["name"]} failed its saved content check.')
                write_file(f'{location}/{item["name"]}', content, 'result file')
        write_file('condition-marks.json', json_bytes(snapshot['observations']), 'condition notes')
        write_file('cut-tickets.json', json_bytes(snapshot['cuts']), 'material issue records')
        write_file('emboss-acceptance.json', json_bytes(snapshot.get('emboss_checks', [])), 'emboss trial acceptance checks')
        archive.writestr('manifest.json', json_bytes(manifest))
    if output.tell() > MAX_ARCHIVE:
        raise WorkbenchError('The final archive exceeds the download budget. Export without original images.')
    return output.getvalue(), manifest['summary']


def _safe_member(name):
    if '\\' in name or not name or len(name) > 165:
        return False
    pieces = name.split('/')
    return all(piece not in ('', '.', '..') and ':' not in piece for piece in pieces)


def open_evidence_package(raw):
    if not raw or len(raw) > MAX_ARCHIVE:
        raise WorkbenchError('Choose a Tessera evidence archive within the upload allowance.')
    try:
        with ZipFile(BytesIO(raw), 'r') as archive:
            return inspect_manifest(archive)
    except (BadZipFile, RuntimeError, ValueError, OSError, NotImplementedError) as exc:
        if isinstance(exc, WorkbenchError):
            raise
        raise WorkbenchError('The evidence package could not be read.') from exc


def inspect_manifest(archive):
    entries = archive.infolist()
    if len(entries) > MAX_MEMBERS or sum(file.file_size for file in entries) > MAX_UNPACKED:
        raise WorkbenchError('The package expands beyond the evidence allowance.')
    name_index = {}
    for item in entries:
        if item.is_dir() or not _safe_member(item.filename) or item.filename in name_index:
            raise WorkbenchError('The package has invalid or repeated evidence paths.')
        if item.flag_bits & 1:
            raise WorkbenchError('Encrypted items cannot be checked.')
        name_index[item.filename] = item
    if 'manifest.json' not in name_index:
        raise WorkbenchError('This ZIP has no Tessera evidence manifest.')
    if name_index['manifest.json'].file_size > 4 * 1024 * 1024:
        raise WorkbenchError('The manifest size exceeds the verification limit.')
    manifest = json.loads(archive.read('manifest.json'))
    if not isinstance(manifest, dict) or manifest.get('format') != ARCHIVE_TAG or not isinstance(manifest.get('files'), dict):
        raise WorkbenchError('The Tessera manifest format is not recognised.')
    recorded = manifest['files']
    missing = sorted(set(recorded) - set(name_index))
    extra = sorted(set(name_index) - set(recorded) - {'manifest.json'})
    rows = []
    damaged = []
    for name, row in recorded.items():
        if not _safe_member(name) or not isinstance(row, dict) or not FINGERPRINT.fullmatch(str(row.get('sha256', ''))):
            raise WorkbenchError('A manifest record has an invalid path or fingerprint.')
        if name not in name_index:
            continue
        hasher = sha256()
        with archive.open(name) as handle:
            for chunk in iter(lambda: handle.read(256 * 1024), b''):
                hasher.update(chunk)
        actual_sha = hasher.hexdigest()
        size = name_index[name].file_size
        passed = actual_sha == row['sha256'] and size == row.get('bytes')
        rows.append({'path': name, 'kind': row.get('kind'), 'bytes': size, 'sha256': actual_sha, 'status': 'verified' if passed else 'changed'})
        if not passed:
            damaged.append(name)
    details = {'verified': not missing and not extra and not damaged, 'archive_title': manifest.get('title'), 'declared_summary': manifest.get('summary'),
               'missing_files': missing, 'unlisted_files': extra, 'changed_files': damaged, 'compared': len(rows), 'declared': len(recorded)}
    return rows, details


def photo_contact_sheet(repo, board, records, label):
    title = string(label, 'Contact sheet caption', 100)
    records = list(records)
    if not records:
        raise WorkbenchError('Add photos to the board to build a contact sheet.')
    art = []
    rows = []
    for start in range(0, len(records), 12):
        block = records[start:start + 12]
        paper = Image.new('RGB', (1488, 1052), (249, 245, 229))
        draw = ImageDraw.Draw(paper)
        draw.text((36, 24), title, font=measure_font(38), fill=(29, 52, 52))
        draw.text((38, 75), f'Photo reference sheet / Page {len(art) + 1}', font=measure_font(19), fill=(84, 109, 99))
        draw.line((37, 111, 1450, 111), fill=(152, 171, 148), width=1)
        for i, asset in enumerate(block):
            column, row = i % 4, i // 4
            x, y = 38 + 356 * column, 138 + 295 * row
            with Image.open(BytesIO(repo.source_thumbnail(board, asset))) as photo:
                edition = ImageOps.contain(photo.convert('RGBA'), (326, 213), method=Image.Resampling.LANCZOS)
                draw.rectangle((x, y, x + 328, y + 213), fill=(35, 50, 50))
                paper.paste(edition, (x + (328 - edition.width) // 2, y + (213 - edition.height) // 2), edition)
            draw.text((x + 1, y + 222), asset['title'][:31], font=measure_font(18), fill=(46, 64, 65))
            draw.text((x + 1, y + 247), f'{asset["width"]} × {asset["height"]} px / {asset["original_sha"][:10]}', font=measure_font(14), fill=(84, 109, 99))
            rows.append({'photo': asset['id'], 'page': len(art) + 1, 'title': asset['title'], 'source_filename': asset['filename'],
                         'original_sha': asset['original_sha'], 'opaque_pixels': asset['usable_pixels']})
        art.append(paper)
    preview = art[0].copy()
    preview.thumbnail((1140, 780), Image.Resampling.LANCZOS)
    return rows, {'pages': len(art), 'photos': len(rows)}, {
        'photo-contact.pdf': encode_image(art[0], 'PDF', save_all=True, append_images=art[1:], resolution=127),
        'contact-preview.png': encode_image(preview),
    }


def audit_sources(repo, board):
    snapshot = repo.archive_snapshot(board)
    fingerprints = {}
    rows = []
    for item in snapshot['photos']:
        for role, field, size in [('original', 'original_sha', item['bytes']), ('normalized', 'image_sha', None)]:
            rows.append(_fingerprint_row(repo, fingerprints, item['title'], item['id'], role, item[field], size))
    for result in snapshot['operations']:
        for file in result['artifacts']:
            rows.append(_fingerprint_row(repo, fingerprints, result['title'], result['id'], file['name'], file['sha'], file['bytes']))
    summary = {'checked_records': len(rows), 'unique_blobs': len(fingerprints),
               'healthy': all(item['status'] == 'verified' for item in rows), 'counts': dict(Counter(item['status'] for item in rows))}
    return rows, summary


def _fingerprint_row(repo, cache, label, key, role, expected, size):
    if expected not in cache:
        try:
            path = repo.blob(expected)
            actual = sha256()
            with path.open('rb') as file:
                for chunk in iter(lambda: file.read(256 * 1024), b''):
                    actual.update(chunk)
            cache[expected] = (actual.hexdigest(), path.stat().st_size)
        except (WorkbenchError, OSError):
            cache[expected] = (None, None)
    existing, actual_size = cache[expected]
    ok = existing == expected and (size is None or actual_size == size)
    status = 'verified' if ok else 'missing' if existing is None else 'changed'
    return {'name': label, 'record': key, 'role': role, 'status': status, 'sha256': expected, 'size': actual_size}
