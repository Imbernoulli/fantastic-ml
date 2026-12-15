"""Regenerate scripts/fm_path_{common,eval}.py from edits/ and re-pin the sha256 of the five trusted
modules (those two, fm_path_train.py, fm_path_worker.py, fm_path_ipc.py) in scripts/set_{a,b,c}.sh.
Run after editing any of them:  python3 scripts/_sync_trusted.py"""
import hashlib, re, shutil
from pathlib import Path
T = Path(__file__).resolve().parent.parent
for name in ("fm_path_common.py", "fm_path_eval.py"):
    shutil.copyfile(T / "edits" / name, T / "scripts" / name)
PINS = {"EVAL_SHA256": "fm_path_eval.py", "COMMON_SHA256": "fm_path_common.py", "TRAIN_SHA256": "fm_path_train.py",
        "WORKER_SHA256": "fm_path_worker.py", "IPC_SHA256": "fm_path_ipc.py"}
dig = {n: hashlib.sha256((T / "scripts" / n).read_bytes()).hexdigest() for n in PINS.values()}
for sh in ("set_a.sh", "set_b.sh", "set_c.sh"):
    p = T / "scripts" / sh
    s = p.read_text()
    for var, name in PINS.items():
        s, n = re.subn(rf"^{var}=\w+$", f"{var}={dig[name]}", s, flags=re.M)
        assert n == 1, (sh, var)
    p.write_text(s)
print(dig)
