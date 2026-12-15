"""Bounded, lossless scientific-output export before Harbor SAVE_PATH cleanup.

Copies all regular output files except explicit HF/dataset caches and pretrained
weight filenames. Explanation tensors, native filter/intervention journals,
protocols, JSON, logs and TensorBoard files are retained. Never follows links.
A failed/incomplete export must leave the source tree unreclaimed.

--verifier-copy RELATIVE=PATH (any number): the file exported under RELATIVE is read from PATH,
the verifier's own copy of it (artifact_copy.py), and the source's file of that name is not
opened. A RELATIVE whose PATH is absent is listed as excluded and not exported.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time


def _atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('w') as handle:
        json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    temporary.replace(path)


def export_tree(source, destination, *, max_bytes=2<<30, deadline_seconds=120, copies=None):
    source,destination=Path(source),Path(destination);copies=dict(copies or {})
    if source.is_symlink() or not source.is_dir():raise ValueError('source must be a real directory')
    if destination.resolve().is_relative_to(source.resolve()):raise ValueError('export must be outside reclaimed source')
    destination.mkdir(parents=True,mode=0o700,exist_ok=True)
    info=destination.lstat()
    if destination.is_symlink() or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700:
        raise ValueError('unsafe export directory')
    started=time.monotonic();receipt=dict(version=1,source=str(source),destination=str(destination),
        complete=False,max_bytes=max_bytes,deadline_seconds=deadline_seconds,files=[],excluded=[],bytes=0)
    if copies:receipt['verifier_copy']=[]
    manifest=destination/'EXPORT_MANIFEST.json';_atomic_json(manifest,receipt)
    def budget():
        if time.monotonic()-started>deadline_seconds:raise TimeoutError('export deadline exceeded')
    try:
        paths=[]
        for directory,children,files in os.walk(source,followlinks=False):
            budget();base=Path(directory)
            for name in list(children):
                path=base/name;relative=path.relative_to(source).as_posix()
                reason='symlink' if path.is_symlink() else 'HF or dataset cache' if name in {'hf_datasets','.cache','huggingface','hub'} or name.startswith('models--') else None
                if reason:children.remove(name);receipt['excluded'].append(dict(path=relative,reason=reason))
            paths.extend(base/name for name in files)
        for path in sorted(paths):
            budget();relative=path.relative_to(source).as_posix()
            if relative in copies:
                # the verifier's own copy of this name: the source's file is not opened
                path=Path(copies[relative])
                try:before=path.lstat()
                except FileNotFoundError:
                    receipt['excluded'].append(dict(path=relative,reason="not in the verifier's own copy"));continue
            else:before=path.lstat()
            if not stat.S_ISREG(before.st_mode):
                receipt['excluded'].append(dict(path=relative,reason='symlink or nonregular file'));continue
            if re.fullmatch(r'(?:pytorch_model(?:-\d+-of-\d+)?\.bin|model(?:-\d+-of-\d+)?\.safetensors)',path.name):
                receipt['excluded'].append(dict(path=relative,reason='pretrained weight filename'));continue
            if receipt['bytes']+before.st_size>max_bytes:raise ValueError('export byte budget exceeded; source must remain')
            target=destination/'files'/relative;target.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            temporary=target.with_name(target.name+'.export-partial');digest=hashlib.sha256()
            # O_NOFOLLOW closes a source symlink swap; no deserialisation occurs.
            descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
            with os.fdopen(descriptor,'rb') as reader,temporary.open('wb') as writer:
                os.chmod(temporary,0o600)
                while block:=reader.read(1<<20):
                    budget();writer.write(block);digest.update(block)
                writer.flush();os.fsync(writer.fileno())
                after=os.fstat(reader.fileno())
            if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
                raise ValueError('scientific source changed during export')
            with temporary.open('rb')as reader:target_sha=hashlib.file_digest(reader,'sha256').hexdigest()
            if target_sha!=digest.hexdigest():raise ValueError('export roundtrip hash mismatch')
            temporary.replace(target)
            receipt['files'].append(dict(path=relative,bytes=before.st_size,sha256=target_sha));receipt['bytes']+=before.st_size
            if relative in copies:receipt['verifier_copy'].append(relative)
        receipt.update(complete=True,file_count=len(receipt['files']),elapsed_sec=time.monotonic()-started)
    except BaseException as exc:
        receipt.update(error_class=type(exc).__name__,elapsed_sec=time.monotonic()-started)
        _atomic_json(manifest,receipt)
        raise
    _atomic_json(manifest,receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--max-bytes',type=int,default=2<<30);parser.add_argument('--deadline-seconds',type=float,default=120)
    parser.add_argument('--verifier-copy',action='append',default=[],metavar='RELATIVE=PATH')
    args=parser.parse_args()
    if not args.source.exists():return
    export_tree(args.source,args.destination,max_bytes=args.max_bytes,deadline_seconds=args.deadline_seconds,
        copies=dict(item.split('=',1) for item in args.verifier_copy))


if __name__=='__main__':main()
