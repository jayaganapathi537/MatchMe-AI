"""Local consent-based feedback storage. No image or request metadata is accepted."""
import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

FEEDBACK_DIR = Path(__file__).resolve().parent.parent / 'feedback'
Rating = Annotated[int, Field(strict=True, ge=1, le=5)]
Tone = Annotated[str, Field(pattern=r'^MST-(10|[1-9])$')]
Source = Literal['manual', 'experimental', 'model-predicted', 'user-corrected']


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    submission_id: UUID
    consent: StrictBool
    helpful: StrictBool
    skin_profile_rating: Rating
    palette_rating: Rating
    outfit_rating: Rating | None = None
    skin_tone: Tone
    tone_source: Source
    undertone: Literal['warm', 'cool', 'neutral', 'unknown']
    undertone_source: Source
    model_version: str | None = Field(default=None, max_length=80)
    reported_skin_tone: Tone | None = None
    reported_undertone: Literal['warm', 'cool', 'neutral', 'not sure'] | None = None
    comments: str | None = Field(default=None, max_length=500)

    @model_validator(mode='after')
    def require_consent(self):
        if not self.consent:
            raise ValueError('Explicit consent is required.')
        if self.model_version and 'model-predicted' not in (self.tone_source, self.undertone_source):
            raise ValueError('Model version only applies to model predictions.')
        return self


class FeedbackReceipt(BaseModel):
    reference_id: UUID
    status: Literal['accepted'] = 'accepted'


@contextmanager
def storage_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(directory / '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield directory / 'responses.jsonl'
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def store_feedback(payload, directory=None):
    with storage_lock(directory or FEEDBACK_DIR) as path:
        records = read_records(path)
        data = payload.model_dump(mode='json')
        for record in records:
            if record.get('submission_id') == data['submission_id']:
                if any(record.get(key) != value for key, value in data.items()):
                    raise ValueError('Submission reference was already used with different feedback.')
                return FeedbackReceipt(reference_id=record['reference_id'])
        record = {**data, 'reference_id': str(uuid4()), 'timestamp': datetime.now(timezone.utc).isoformat()}
        with open(path, 'a', encoding='utf-8') as handle:
            os.chmod(path, 0o600)
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        return FeedbackReceipt(reference_id=record['reference_id'])


def delete_feedback(reference_id, directory=None):
    reference_id = str(UUID(str(reference_id)))
    with storage_lock(directory or FEEDBACK_DIR) as path:
        records = read_records(path)
        remaining = [row for row in records if row.get('reference_id') != reference_id]
        if len(remaining) == len(records):
            return False
        temporary = path.with_suffix('.tmp')
        try:
            with open(temporary, 'w', encoding='utf-8') as handle:
                os.chmod(temporary, 0o600)
                for row in remaining:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return True


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Delete local feedback by receipt reference ID.')
    parser.add_argument('--delete', required=True, type=UUID)
    args = parser.parse_args()
    print('Deleted.' if delete_feedback(args.delete) else 'Reference not found.')
