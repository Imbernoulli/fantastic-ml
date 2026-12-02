"""Regenerate scripts/fm_path_{common,eval}.py from edits/ and re-pin their sha256 in
scripts/set_{a,b,c}.sh.  Run after editing either module:  python3 scripts/_sync_trusted.py"""
import hashlib, re, shutil
from pathlib import Path
T = Path(__file__).resolve().parent.parent
for name in ("fm_path_common.py", "fm_path_eval.py"):
    shutil.copyfile(T / "edits" / name, T / "scripts" / name)
dig = {n: hashlib.sha256((T / "scripts" / n).read_bytes()).hexdigest() for n in ("fm_path_eval.py", "fm_path_common.py")}
for sh in ("set_a.sh", "set_b.sh", "set_c.sh"):
    p = T / "scripts" / sh
    s = p.read_text()
    s = re.sub(r"^EVAL_SHA256=\w+$", f"EVAL_SHA256={dig['fm_path_eval.py']}", s, flags=re.M)
    s = re.sub(r"^COMMON_SHA256=\w+$", f"COMMON_SHA256={dig['fm_path_common.py']}", s, flags=re.M)
    p.write_text(s)
print(dig)
