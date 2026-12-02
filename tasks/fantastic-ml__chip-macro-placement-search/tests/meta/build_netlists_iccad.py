"""Build the compact ICCAD2015 netlists in this task's format with
BBOPlace-Bench's own DEF reader (lamda-bbo/BBOPlace-Bench @49d0690d,
src/utils/read_benchmark/read_def.py: the 512 largest modules by area are the
macros) and its MGO ranking (area_sum, descending) and 224 x 224 grid (canvas =
the core box, rectangular pitch grid_size_x/y). Benchmarks: BBOPlace-Bench's
ICCAD2015 package (Google Drive 1JEC17FmL2cM8BEAewENvRyG6aWxH53mX).

  python build_netlists_iccad.py <BBOPlace-Bench> <iccad2015 dir> <outdir> design...
"""
import math, os, pickle, sys, types, hashlib
from types import SimpleNamespace
bbo, bench, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, bbo)
sys.modules.setdefault("ray", types.SimpleNamespace(remote=lambda *a, **k: (lambda f: f)))
import importlib.util
# load src/placer/{basic,mgo}_placer.py without src/placer/__init__.py (which
# imports the SP placer's igraph dependency); ray is stubbed (unused here)
_pkg = types.ModuleType("src.placer"); _pkg.__path__ = [os.path.join(bbo, "src", "placer")]
import src  # noqa: E402
sys.modules["src.placer"] = _pkg
def _load(name):
    spec = importlib.util.spec_from_file_location("src.placer." + name, os.path.join(bbo, "src", "placer", name + ".py"))
    m = importlib.util.module_from_spec(spec); sys.modules["src.placer." + name] = m; spec.loader.exec_module(m); return m
_load("basic_placer")
MGO = _load("mgo_placer").MaskGuidedOptimizationPlacer
from src.placedb import PlaceDB
os.makedirs(out, exist_ok=True)


def load(design):
    args = SimpleNamespace(benchmark=design, n_macro=512, n_grid_x=224, n_grid_y=224, rank_key="area_sum",
                           benchmark_type="def", benchmark_path=os.path.join(bench, design))
    db = PlaceDB(args)
    pl = MGO.__new__(MGO)
    pl.args, pl.placedb = args, db
    pl.n_grid_x, pl.n_grid_y = 224, 224
    pl.canvas_width, pl.canvas_height = db.canvas_width, db.canvas_height
    pl.grid_width, pl.grid_height = db.canvas_width / 224, db.canvas_height / 224
    pl.ranked_macro = pl._rank_macro()
    pl.scale_size = {m: {"size_x": math.ceil(db.node_info[m]["size_x"] / pl.grid_width),
                         "size_y": math.ceil(db.node_info[m]["size_y"] / pl.grid_height)} for m in pl.ranked_macro}
    return db, pl


if __name__ == "__main__":
    for design in sys.argv[4:]:
        db, pl = load(design)
        d = {
            "node_info": {m: {"x": db.node_info[m]["size_x"], "y": db.node_info[m]["size_y"]} for m in db.macro_lst},
            "net_info": {n: {"nodes": {m: {"x_offset": v["x_offset"], "y_offset": v["y_offset"]}
                                       for m, v in net["nodes"].items()}}
                         for n, net in db.net_info.items()},
            "node_id_ls": list(pl.ranked_macro),
            "grid_num": 224,
            "grid_size": pl.grid_width,
            "grid_size_x": pl.grid_width,
            "grid_size_y": pl.grid_height,
            "n_macros": len(pl.ranked_macro),
            "canvas": [db.canvas_lx, db.canvas_ly, db.canvas_ux, db.canvas_uy],
            "units": "micron",
        }
        p = os.path.join(out, design + ".pkl")
        pickle.dump(d, open(p, "wb"), protocol=4)
        print(design, d["n_macros"], len(d["net_info"]), d["grid_size_x"], d["grid_size_y"], d["canvas"],
              hashlib.sha256(open(p, "rb").read()).hexdigest(), flush=True)
