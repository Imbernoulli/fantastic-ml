"""Observe existing native intervention batches, preserving partial failures."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time


def _serialise(value):
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if hasattr(value,'item'):return value.item()
    raise TypeError(type(value).__name__)


def _json(value):return json.dumps(value,default=_serialise,sort_keys=True,allow_nan=False)


@contextmanager
def retain_intervention_batches(directory,metadata):
    import experiments.pyvene_core as native
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    original=native._batched_interchange_intervention;count=0;started=time.monotonic()
    receipt=dict(metadata=metadata,complete=False,extra_native_calls=0)
    def save():
        temporary=directory/'receipt.tmp';temporary.write_text(_json(receipt)+'\n');temporary.replace(directory/'receipt.json')
    save()
    with (directory/'batches.jsonl').open('x')as journal:
        def observed(*args,**kwargs):
            nonlocal count
            result=original(*args,**kwargs)
            batch=kwargs['batch'] if 'batch'in kwargs else args[2]
            units=kwargs['model_units_list'] if 'model_units_list'in kwargs else args[3]
            journal.write(_json(dict(batch_index=count,inputs=batch,model_units=str(units),
                output_scores=kwargs.get('output_scores',False),raw_outputs=result))+'\n')
            journal.flush();count+=1
            return result
        native._batched_interchange_intervention=observed
        try:
            yield
            receipt['complete']=True
        finally:
            native._batched_interchange_intervention=original
            receipt.update(native_batches=count,elapsed_sec=time.monotonic()-started,
                journal_sha256=hashlib.sha256((directory/'batches.jsonl').read_bytes()).hexdigest())
            save()
