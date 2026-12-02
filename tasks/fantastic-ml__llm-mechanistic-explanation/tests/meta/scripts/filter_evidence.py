"""Retain native correctness-filter inputs, outputs and surviving datasets.

Observes the existing generate/dump calls; it never adds a model call or reuses
a cache automatically. Reuse requires the exact bundle/model/data/phase audit.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time


def _serialise(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().tolist()
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(type(value).__name__)


def _json(value):
    return json.dumps(value, default=_serialise, sort_keys=True, allow_nan=False)


def _datasets(data):
    return {name: value.dataset.to_dict() if hasattr(value.dataset, 'to_dict') else value.dataset
            for name, value in data.items()}


def filter_with_evidence(pipeline, data, operation, directory, metadata):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=_json(_datasets(data)).encode()
    (directory/'inputs.json').write_bytes(source)
    receipt=dict(metadata=metadata, input_sha256=hashlib.sha256(source).hexdigest(),
        completed=False, automatic_cache_reuse=False,
        reuse_requires='exact model weights/dtype, data/order, native filter/checker, generation and phase',
        extra_generate_calls=0, extra_dump_calls=0)
    def write_receipt():
        temporary=directory/'receipt.tmp';temporary.write_text(_json(receipt)+'\n');temporary.replace(directory/'receipt.json')
    write_receipt()
    original_generate,original_dump=pipeline.generate,pipeline.dump
    pending=[];calls=0;started=time.monotonic()
    with (directory/'base_predictions.jsonl').open('x') as journal:
        def generate(inputs,*args,**kwargs):
            pending.append(json.loads(_json(inputs)))
            return original_generate(inputs,*args,**kwargs)
        def dump(outputs,*args,**kwargs):
            nonlocal calls
            result=original_dump(outputs,*args,**kwargs)
            if len(pending)!=1:
                raise RuntimeError('native filter generate/dump pairing changed')
            journal.write(_json(dict(call=calls,inputs=pending.pop(),predictions=result))+'\n')
            journal.flush();calls+=1
            return result
        pipeline.generate,pipeline.dump=generate,dump
        try:
            filtered=operation()
        finally:
            pipeline.generate,pipeline.dump=original_generate,original_dump
    if pending:
        raise RuntimeError('native filter generation was not decoded')
    destination=_json(_datasets(filtered)).encode();(directory/'filtered.json').write_bytes(destination)
    receipt.update(completed=True, native_generate_and_dump_calls=calls,
        elapsed_sec=time.monotonic()-started, filtered_sha256=hashlib.sha256(destination).hexdigest(),
        prediction_journal_sha256=hashlib.sha256((directory/'base_predictions.jsonl').read_bytes()).hexdigest())
    write_receipt()
    return filtered
