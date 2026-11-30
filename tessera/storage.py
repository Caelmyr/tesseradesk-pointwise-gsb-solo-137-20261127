from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .imaging import WorkbenchError, encode_frame, preview_frame, read_image, string

IDENTIFIER = re.compile(r'^[a-f0-9]{16}$')
ARTIFACT_NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,76}\.(png|pdf|csv|zip|json)$')
WORKSPACE_LIMIT = 96
MAX_PHOTOS = 72
MAX_OPERATIONS = 700
MAX_ASSET_BYTES = 920 * 1024 * 1024
MAX_RESULT_BYTES = 48 * 1024 * 1024

SCHEMA = '''
CREATE TABLE IF NOT EXISTS boards (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    notes TEXT NOT NULL,
    created TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    board TEXT NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    original_sha TEXT NOT NULL,
    image_sha TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    usable_pixels INTEGER NOT NULL,
    source TEXT NOT NULL,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY,
    board TEXT NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    source_ids TEXT NOT NULL,
    settings TEXT NOT NULL,
    data_rows TEXT NOT NULL,
    details TEXT NOT NULL,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    operation TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    sha TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    PRIMARY KEY(operation, name)
);
CREATE TABLE IF NOT EXISTS cuts (
    id TEXT PRIMARY KEY,
    board TEXT NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    donor TEXT NOT NULL REFERENCES operations(id),
    template TEXT NOT NULL REFERENCES operations(id),
    fit TEXT NOT NULL REFERENCES operations(id),
    option_index INTEGER NOT NULL,
    name TEXT NOT NULL,
    placement TEXT NOT NULL,
    resolution REAL NOT NULL,
    issued_at TEXT NOT NULL,
    UNIQUE(fit, option_index)
);
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY,
    board TEXT NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    photo TEXT NOT NULL REFERENCES photos(id),
    operation TEXT REFERENCES operations(id),
    geometry TEXT NOT NULL,
    label TEXT NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    notes TEXT NOT NULL,
    created TEXT NOT NULL,
    modified TEXT NOT NULL,
    version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS observation_events (
    observation TEXT NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    priority TEXT NOT NULL,
    notes TEXT NOT NULL,
    created TEXT NOT NULL,
    PRIMARY KEY(observation, version)
);
CREATE TABLE IF NOT EXISTS emboss_checks (
    id TEXT PRIMARY KEY,
    board TEXT NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    schedule TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    photo TEXT REFERENCES photos(id),
    observed_deg REAL,
    signed_deg REAL,
    difference_deg REAL,
    tolerance_deg REAL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS photos_board_idx ON photos(board, created);
CREATE INDEX IF NOT EXISTS operations_board_idx ON operations(board, created);
CREATE INDEX IF NOT EXISTS cuts_donor_idx ON cuts(board, donor, issued_at);
CREATE INDEX IF NOT EXISTS observations_board_idx ON observations(board, modified);
CREATE INDEX IF NOT EXISTS emboss_checks_schedule_idx ON emboss_checks(board, schedule, created);
'''


def timestamp():
    return datetime.now(UTC).isoformat(timespec='milliseconds')


def new_id():
    return uuid4().hex[:16]


def digest(data):
    return sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def checked_id(value, label):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise WorkbenchError(f'Invalid {label.lower()} identifier.')
    return value


def source_name(value):
    if not isinstance(value, str):
        return 'image'
    cleaned = Path(value.replace('\\', '/')).name.strip()
    return ''.join(char for char in cleaned[:120] if char.isprintable()) or 'image'


def valid_artifact_name(value):
    if not isinstance(value, str) or not ARTIFACT_NAME.fullmatch(value):
        raise WorkbenchError('Invalid result filename.')
    return value


def _plain_operation(row):
    converted = dict(row)
    for key in ('source_ids', 'settings', 'data_rows', 'details'):
        converted[key] = json.loads(converted[key])
    return converted


def _plain_cut(row):
    converted = dict(row)
    converted['placement'] = json.loads(converted['placement'])
    return converted


def _plain_observation(row):
    converted = dict(row)
    converted['geometry'] = json.loads(converted['geometry'])
    return converted


class Repository:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / 'tessera.sqlite3'
        self.blobs = self.root / 'blobs'
        self.blobs.mkdir(exist_ok=True)
        with self.connection() as conn:
            conn.execute('PRAGMA journal_mode = WAL')
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self, write=False):
        conn = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        try:
            if write:
                conn.execute('BEGIN IMMEDIATE')
            yield conn
            if write:
                conn.execute('COMMIT')
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _where_one(conn, query, params, label):
        row = conn.execute(query, params).fetchone()
        if row is None:
            raise WorkbenchError(f'{label} could not be found on this board.')
        return row

    def _blob(self, fingerprint):
        return self.blobs / fingerprint[:2] / fingerprint

    def _put(self, raw):
        fingerprint = digest(raw)
        path = self._blob(fingerprint)
        if not path.is_file():
            path.parent.mkdir(exist_ok=True)
            scratch = path.parent / f'{fingerprint}.{new_id()}.tmp'
            try:
                scratch.write_bytes(raw)
                os.replace(scratch, path)
            finally:
                scratch.unlink(missing_ok=True)
        return fingerprint

    def blob(self, fingerprint):
        if not isinstance(fingerprint, str) or re.fullmatch(r'[0-9a-f]{64}', fingerprint) is None:
            raise WorkbenchError('Invalid content fingerprint.')
        path = self._blob(fingerprint)
        if not path.is_file():
            raise WorkbenchError('This file is missing from the local evidence store.')
        return path

    def _touch(self, conn, board, when):
        conn.execute('UPDATE boards SET updated = ? WHERE id = ?', (when, board))

    def list_boards(self):
        with self.connection() as conn:
            rows = conn.execute('''
                SELECT b.*, (SELECT count(*) FROM photos p WHERE p.board = b.id) AS photo_count,
                       (SELECT count(*) FROM operations r WHERE r.board = b.id) AS result_count,
                       (SELECT count(*) FROM observations o WHERE o.board = b.id AND o.status != 'closed') AS open_observations
                  FROM boards b ORDER BY updated DESC, id LIMIT ?
            ''', (WORKSPACE_LIMIT,))
            return [dict(row) for row in rows]

    def create_board(self, title, notes=''):
        title = string(title, 'Board title', 100)
        notes = string(notes, 'Board notes', 2000, allow_empty=True)
        key = new_id()
        date = timestamp()
        with self.connection(write=True) as conn:
            if conn.execute('SELECT count(*) FROM boards').fetchone()[0] >= WORKSPACE_LIMIT:
                raise WorkbenchError(f'This installation supports at most {WORKSPACE_LIMIT} boards.')
            conn.execute('INSERT INTO boards VALUES (?, ?, ?, ?, ?)', (key, title, notes, date, date))
        return self.get_board(key)

    def get_board(self, key):
        with self.connection() as conn:
            return dict(self._where_one(conn, 'SELECT * FROM boards WHERE id = ?', (checked_id(key, 'Board'),), 'Board'))

    def update_board(self, board, title, notes):
        title = string(title, 'Board title', 100)
        notes = string(notes, 'Board notes', 2000, allow_empty=True)
        self.get_board(board)
        with self.connection(write=True) as conn:
            conn.execute('UPDATE boards SET title = ?, notes = ?, updated = ? WHERE id = ?', (title, notes, timestamp(), board))
        return self.get_board(board)

    def list_photos(self, board):
        self.get_board(board)
        with self.connection() as conn:
            return [dict(row) for row in conn.execute('SELECT * FROM photos WHERE board = ? ORDER BY created, id', (board,))]

    def get_photo(self, board, photo):
        with self.connection() as conn:
            row = self._where_one(conn, 'SELECT * FROM photos WHERE board = ? AND id = ?', (board, checked_id(photo, 'Photo')), 'Photo')
            return dict(row)

    def prepare_photo(self, raw, title, filename, source):
        frame = read_image(raw)
        filename = source_name(filename)
        title = string(title or Path(filename).stem, 'Photo title', 100)
        cols = ('id', 'title', 'filename', 'width', 'height', 'original_sha', 'image_sha', 'bytes', 'usable_pixels', 'source', 'created')
        fields = (new_id(), title, filename, frame.width, frame.height, digest(raw), digest(encode_frame(frame)),
                  len(raw), int(frame.valid.sum()), source, timestamp())
        return dict(zip(cols, fields)), (raw, encode_frame(frame))

    def add_photos(self, board, items):
        self.get_board(board)
        prepared = [self.prepare_photo(*item) for item in items]
        inserted = []
        with self.connection(write=True) as conn:
            count, consumed = conn.execute('SELECT count(*), coalesce(sum(bytes), 0) FROM photos WHERE board = ?', (board,)).fetchone()
            if count + len(prepared) > MAX_PHOTOS:
                raise WorkbenchError(f'A board can hold up to {MAX_PHOTOS} photographs.')
            if consumed + sum(record['bytes'] for record, _ in prepared) > MAX_ASSET_BYTES:
                raise WorkbenchError('This board would exceed its total source image allowance.')
            for photo, (original, encoding) in prepared:
                self._put(original)
                self._put(encoding)
                photo['board'] = board
                conn.execute('''INSERT INTO photos (id, board, title, filename, width, height, original_sha, image_sha, "bytes",
                                 usable_pixels, source, created) VALUES (:id,:board,:title,:filename,:width,:height,:original_sha,
                                 :image_sha,:bytes,:usable_pixels,:source,:created)''', photo)
                inserted.append(photo)
            self._touch(conn, board, timestamp())
        return inserted

    def photo_frame(self, board, photo):
        record = self.get_photo(board, photo)
        return read_image(self.blob(record['image_sha']).read_bytes())

    def photo_preview(self, board, photo):
        return preview_frame(self.photo_frame(board, photo), limit=900)

    def source_thumbnail(self, board, record):
        return self.photo_preview(board, record['id'])

    def _op_conn(self, conn, board, task_id):
        row = self._where_one(conn, 'SELECT * FROM operations WHERE board = ? AND id = ?', (board, checked_id(task_id, 'Result')), 'Result')
        data = _plain_operation(row)
        rows = conn.execute('SELECT name, sha, bytes FROM artifacts WHERE operation = ? ORDER BY rowid', (task_id,))
        data['artifacts'] = [dict(a) for a in rows]
        return data

    def get_operation(self, board, operation, required=None):
        with self.connection() as conn:
            details = self._op_conn(conn, board, operation)
        if required is not None and details['kind'] != required:
            raise WorkbenchError(f'Choose a saved {required.replace("-", " ")} result.')
        return details

    def list_operations(self, board):
        self.get_board(board)
        with self.connection() as conn:
            rows = conn.execute('SELECT id, board, kind, title, source_ids, created FROM operations WHERE board = ? ORDER BY created DESC, id', (board,))
            operations = []
            for row in rows:
                converted = dict(row)
                converted['source_ids'] = json.loads(converted['source_ids'])
                operations.append(converted)
            return operations

    def save_operation(self, board, kind, title, source_ids, settings, rows, details, artifacts):
        key = new_id()
        title = string(title, 'Result title', 100)
        source_ids = list(dict.fromkeys(source_ids))
        if sum(len(raw) for raw in artifacts.values()) > MAX_RESULT_BYTES:
            raise WorkbenchError('The result files exceed the board’s single-result budget.')
        encoded = [compact(item) for item in (source_ids, settings, rows, details)]
        if sum(len(item.encode('utf-8')) for item in encoded) > 8 * 1024 * 1024:
            raise WorkbenchError('The result table has too much detail to save in one run.')
        with self.connection(write=True) as conn:
            self._where_one(conn, 'SELECT id FROM boards WHERE id = ?', (board,), 'Board')
            count = conn.execute('SELECT count(*) FROM operations WHERE board = ?', (board,)).fetchone()[0]
            if count >= MAX_OPERATIONS:
                raise WorkbenchError(f'Start a second board after {MAX_OPERATIONS} results.')
            for item in source_ids:
                self._where_one(conn, 'SELECT id FROM photos WHERE board = ? AND id = ?', (board, item), 'Source photo')
            created = timestamp()
            conn.execute('INSERT INTO operations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', (key, board, kind, title, *encoded, created))
            for artifact, raw in artifacts.items():
                conn.execute('INSERT INTO artifacts VALUES (?, ?, ?, ?)', (key, valid_artifact_name(artifact), self._put(raw), len(raw)))
            self._touch(conn, board, created)
        return self.get_operation(board, key)

    def artifact(self, board, operation, name):
        valid_artifact_name(name)
        with self.connection() as conn:
            row = self._where_one(conn, '''SELECT a.* FROM artifacts a JOIN operations o ON a.operation = o.id
                                           WHERE o.board = ? AND a.operation = ? AND a.name = ?''',
                                  (board, checked_id(operation, 'Result'), name), 'Result file')
            return self.blob(row['sha']), dict(row)

    def artifact_frame(self, board, operation, name):
        path, _ = self.artifact(board, operation, name)
        return read_image(path.read_bytes())

    def _cut_list(self, conn, board, donor=None):
        if donor is None:
            data = conn.execute('SELECT * FROM cuts WHERE board = ? ORDER BY issued_at, id', (board,))
        else:
            data = conn.execute('SELECT * FROM cuts WHERE board = ? AND donor = ? ORDER BY issued_at, id', (board, donor))
        return [_plain_cut(row) for row in data]

    def list_cuts(self, board, donor=None):
        self.get_board(board)
        with self.connection() as conn:
            return self._cut_list(conn, board, donor)

    def commit_cut(self, board, fit_id, option_index, label, check):
        with self.connection(write=True) as conn:
            fit = self._op_conn(conn, board, fit_id)
            if fit['kind'] != 'stock-fitting':
                raise WorkbenchError('Only a saved stock-fitting choice can be cut.')
            options = fit['data_rows']
            if not 1 <= option_index <= len(options):
                raise WorkbenchError('Choose a listed fit option.')
            existing = conn.execute('SELECT * FROM cuts WHERE board = ? AND fit = ? AND option_index = ?', (board, fit_id, option_index)).fetchone()
            if existing is not None:
                return _plain_cut(existing), False
            donor = self._op_conn(conn, board, fit['details']['donor'])
            template = self._op_conn(conn, board, fit['details']['template'])
            used = self._cut_list(conn, board, donor['id'])
            placement = options[option_index - 1]
            resolution = fit['details']['resolution']
            check(donor, template, [item['placement'] for item in used], placement, resolution)
            key = new_id()
            issued_at = timestamp()
            name = string(label or placement['template_name'], 'Cut ticket', 100)
            conn.execute('INSERT INTO cuts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                         (key, board, donor['id'], template['id'], fit_id, option_index, name, compact(placement), resolution, issued_at))
            self._touch(conn, board, issued_at)
            return _plain_cut(conn.execute('SELECT * FROM cuts WHERE id = ?', (key,)).fetchone()), True

    def add_observation(self, board, photo, operation, geometry, label, category, priority, notes):
        self.get_photo(board, photo)
        if operation is not None:
            source_ids = self.get_operation(board, operation)['source_ids']
            if photo not in source_ids:
                raise WorkbenchError('The result was generated from a different photograph.')
        with self.connection(write=True) as conn:
            if conn.execute('SELECT count(*) FROM observations WHERE board = ?', (board,)).fetchone()[0] >= 750:
                raise WorkbenchError('Start a second board after 750 condition marks.')
            created = timestamp()
            key = new_id()
            conn.execute('INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)',
                         (key, board, photo, operation, compact(geometry), label, category, priority, 'open', notes, created, created))
            conn.execute('INSERT INTO observation_events VALUES (?, 1, ?, ?, ?, ?)', (key, 'open', priority, notes, created))
            self._touch(conn, board, created)
        return self.get_observation(board, key)

    def get_observation(self, board, key):
        with self.connection() as conn:
            row = self._where_one(conn, 'SELECT * FROM observations WHERE board = ? AND id = ?', (board, checked_id(key, 'Condition mark')), 'Condition mark')
            item = _plain_observation(row)
            events = conn.execute('SELECT version, status, priority, notes, created FROM observation_events WHERE observation = ? ORDER BY version', (key,))
            item['events'] = [dict(event) for event in events]
            return item

    def list_observations(self, board, photo=None):
        self.get_board(board)
        with self.connection() as conn:
            if photo is None:
                rows = conn.execute('SELECT * FROM observations WHERE board = ? ORDER BY modified DESC, id', (board,))
            else:
                rows = conn.execute('SELECT * FROM observations WHERE board = ? AND photo = ? ORDER BY modified DESC, id', (board, photo))
            return [_plain_observation(row) for row in rows]

    def update_observation(self, board, key, version, priority, status, notes, allowed_transitions):
        with self.connection(write=True) as conn:
            row = self._where_one(conn, 'SELECT * FROM observations WHERE board = ? AND id = ?', (board, checked_id(key, 'Condition mark')), 'Condition mark')
            if row['version'] != version:
                raise WorkbenchError('The mark changed since you opened it. Reload the board before recording another decision.')
            if status != row['status'] and status not in allowed_transitions[row['status']]:
                raise WorkbenchError('This status change requires a review before closing.')
            if status == row['status'] and notes == row['notes'] and priority == row['priority']:
                return _plain_observation(row)
            modified = timestamp()
            latest = version + 1
            conn.execute('UPDATE observations SET priority = ?, status = ?, notes = ?, modified = ?, version = ? WHERE id = ?',
                         (priority, status, notes, modified, latest, key))
            conn.execute('INSERT INTO observation_events VALUES (?, ?, ?, ?, ?, ?)', (key, latest, status, priority, notes, modified))
            self._touch(conn, board, modified)
        return self.get_observation(board, key)

    def add_emboss_check(self, board, schedule, photo, observed, signed, difference, tolerance, status, reason):
        self.get_operation(board, schedule, 'emboss-schedule')
        key = new_id()
        created = timestamp()
        with self.connection(write=True) as conn:
            self._where_one(conn, 'SELECT id FROM boards WHERE id = ?', (board,), 'Board')
            if photo is not None:
                self._where_one(conn, 'SELECT id FROM photos WHERE board = ? AND id = ?', (board, checked_id(photo, 'Photo')), 'Photo')
            conn.execute('INSERT INTO emboss_checks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                         (key, board, schedule, photo, observed, signed, difference, tolerance, status, reason, created))
            row = self._where_one(conn, 'SELECT details FROM operations WHERE board = ? AND id = ?', (board, schedule), 'Result')
            details = json.loads(row['details'])
            details['acceptance'] = status
            details['acceptance_check'] = key
            conn.execute('UPDATE operations SET details = ? WHERE id = ?', (compact(details), schedule))
            self._touch(conn, board, created)
        return self.get_emboss_check(board, key)

    def get_emboss_check(self, board, key):
        with self.connection() as conn:
            row = self._where_one(conn, 'SELECT * FROM emboss_checks WHERE board = ? AND id = ?',
                                  (board, checked_id(key, 'Emboss check')), 'Emboss check')
            return dict(row)

    def list_emboss_checks(self, board, schedule=None):
        self.get_board(board)
        with self.connection() as conn:
            if schedule is None:
                rows = conn.execute('SELECT * FROM emboss_checks WHERE board = ? ORDER BY created, id', (board,))
            else:
                rows = conn.execute('SELECT * FROM emboss_checks WHERE board = ? AND schedule = ? ORDER BY created, id',
                                    (board, schedule))
            return [dict(row) for row in rows]

    def archive_snapshot(self, board):
        with self.connection() as conn:
            conn.execute('BEGIN')
            raw = self._where_one(conn, 'SELECT * FROM boards WHERE id = ?', (checked_id(board, 'Board'),), 'Board')
            photos = list(conn.execute('SELECT * FROM photos WHERE board = ? ORDER BY created, id', (board,)))
            searches = list(conn.execute('SELECT id FROM operations WHERE board = ? ORDER BY created, id', (board,)))
            marks = list(conn.execute('SELECT * FROM observations WHERE board = ? ORDER BY modified, id', (board,)))
            cuts = self._cut_list(conn, board)
            checks = [dict(item) for item in conn.execute('SELECT * FROM emboss_checks WHERE board = ? ORDER BY created, id', (board,))]
            data = {'board': dict(raw), 'photos': [dict(item) for item in photos],
                    'operations': [self._op_conn(conn, board, row['id']) for row in searches],
                    'observations': [_plain_observation(item) for item in marks], 'cuts': cuts, 'emboss_checks': checks}
            for note in data['observations']:
                rows = conn.execute('SELECT version, status, priority, notes, created FROM observation_events WHERE observation = ? ORDER BY version', (note['id'],))
                note['events'] = [dict(item) for item in rows]
            conn.commit()
            return data
