"""Aggregate local feedback without exporting comments or individual records."""
import argparse
import json
from pathlib import Path
from src.feedback import FEEDBACK_DIR, storage_lock


def rating_summary(rows, question):
    values = [r.get(question) for r in rows if type(r.get(question)) is int and 1 <= r[question] <= 5]
    return {'valid_responses': len(values), 'average': sum(values)/len(values) if values else None,
            'distribution': {str(i): values.count(i) for i in range(1, 6)}}


def agreement(rows, value_key, source_key, correction_key, source):
    comparable = [r for r in rows if r.get(source_key) == source and r.get(correction_key) in
                  ([f'MST-{i}' for i in range(1, 11)] if value_key == 'skin_tone' else ['warm', 'cool', 'neutral'])
                  and r.get(value_key) in ([f'MST-{i}' for i in range(1, 11)] if value_key == 'skin_tone' else ['warm', 'cool', 'neutral'])]
    count = sum(r[value_key] == r[correction_key] for r in comparable)
    return {'comparable_responses': len(comparable), 'agreements': count, 'agreement_percentage': 100*count/len(comparable) if comparable else None}


def summarize(rows):
    helpful = [r['helpful'] for r in rows if type(r.get('helpful')) is bool]
    return {'responses': len(rows), 'ratings': {q: rating_summary(rows, q) for q in ('skin_profile_rating', 'palette_rating', 'outfit_rating')},
            'helpfulness': {'valid_responses': len(helpful), 'yes': sum(helpful), 'percentage': 100*sum(helpful)/len(helpful) if helpful else None},
            'valid_corrections': {'skin_tone': sum(r.get('reported_skin_tone') in [f'MST-{i}' for i in range(1, 11)] for r in rows), 'undertone': sum(r.get('reported_undertone') in ('warm', 'cool', 'neutral', 'not sure') for r in rows)},
            'valid_comments': sum(isinstance(r.get('comments'), str) and len(r['comments']) <= 500 for r in rows),
            'skin_tone_model_agreement': agreement(rows, 'skin_tone', 'tone_source', 'reported_skin_tone', 'model-predicted'),
            'undertone_model_agreement': agreement(rows, 'undertone', 'undertone_source', 'reported_undertone', 'model-predicted'),
            'undertone_experimental_agreement': agreement(rows, 'undertone', 'undertone_source', 'reported_undertone', 'experimental')}


def analyze_records(records):
    rows = [r for r in records if isinstance(r, dict) and r.get('consent') is True]
    groups = {}
    for row in rows:
        tone, undertone, source = row.get('skin_tone'), row.get('undertone'), row.get('tone_source')
        if tone in [f'MST-{i}' for i in range(1, 11)] and undertone in ('warm', 'cool', 'neutral', 'unknown') and source in ('manual', 'experimental', 'model-predicted', 'user-corrected'):
            groups.setdefault(f'{source}/{tone}/{undertone}', []).append(row)
    return {'total_records': len(records), 'total_responses': len(rows),
            'limitations': 'Self-reported agreement is not verified ground truth or model accuracy. Manual profiles are excluded from automatic agreement. Small samples are descriptive only; group counts are reported. Local use only.',
            'overall': summarize(rows),
            'by_tone_source': {source: summarize([r for r in rows if r.get('tone_source') == source]) for source in ('manual', 'experimental', 'model-predicted', 'user-corrected')},
            'palette_usefulness_by_profile': {key: rating_summary(group, 'palette_rating') for key, group in sorted(groups.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=FEEDBACK_DIR)
    args = parser.parse_args()
    records, malformed = [], 0
    with storage_lock(args.directory) as path:
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    malformed += 1
    report = analyze_records(records)
    report['malformed_lines_skipped'] = malformed
    reports = args.directory / 'reports'
    reports.mkdir(exist_ok=True, mode=0o700)
    output = reports / 'aggregate.json'
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    output.chmod(0o600)
    print(f'Aggregate report saved to {output}')


if __name__ == '__main__':
    main()
