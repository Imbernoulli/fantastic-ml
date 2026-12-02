#!/usr/bin/env python3
"""Prepare the original Llama-3-8B checkpoint before building the task image.

Only the official, gated repository is accepted. The credential stays host-side.
The output is a build input; evaluation uses local files with Hub access disabled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request


def digest(path, pin):
    if pin.startswith('blob:'):
        data = path.read_bytes()
        return 'blob:' + hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', default=str(Path(__file__).parents[1] / 'data/original_model_manifest.json'))
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    assert manifest['repo'] == 'meta-llama/Meta-Llama-3-8B'
    out = Path(a.out)
    token = os.environ.get('HF_TOKEN')
    token_file = os.environ.get('HF_TOKEN_FILE')
    if not token and token_file:
        token = Path(token_file).read_text().strip()
    if not token:
        cached = Path(os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface'))) / 'token'
        if cached.is_file():
            token = cached.read_text().strip()
    out.mkdir(parents=True, exist_ok=True)
    for name, pin in manifest['files'].items():
        dst = out / name
        if dst.is_file() and digest(dst, pin) == pin:
            print('verified', name, flush=True)
            continue
        if a.check_only:
            raise SystemExit('missing or unverified file: ' + name)
        if not token:
            raise SystemExit('HF_TOKEN or HF_TOKEN_FILE with access to the official model is required')
        url = 'https://huggingface.co/%s/resolve/%s/%s' % (manifest['repo'], manifest['revision'], name)
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token})
        partial = dst.with_suffix(dst.suffix + '.partial')
        print('fetch', name, flush=True)
        with urllib.request.urlopen(req, timeout=120) as src, partial.open('wb') as f:
            shutil.copyfileobj(src, f, 1 << 24)
        if digest(partial, pin) != pin:
            raise SystemExit('checksum mismatch: ' + name)
        partial.rename(dst)
        print('verified', name, flush=True)
    (out / 'Notice').write_text('Built with Meta Llama 3\n\n'
        'Meta Llama 3 is licensed under the Meta Llama 3 Community License, '
        'Copyright © Meta Platforms, Inc. All Rights Reserved.\n')
    sum_names = list(manifest['files']) + ['Notice']
    sums = ''.join('%s  %s/%s\n' % (digest(out / name, 'sha256'),
                                  manifest['directory'], name)
                   for name in sum_names if name not in ('README.md', 'LICENSE', 'USE_POLICY.md'))
    (out.parent / 'original_model_sha256.txt').write_text(sums)
    print('original checkpoint ready:', manifest['repo'], manifest['revision'], flush=True)


if __name__ == '__main__':
    main()
