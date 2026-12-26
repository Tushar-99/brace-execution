"""DGX port helper: run named units like ub_gate_run.py with a Python audit hook and list every file and folder the
evaluator opens (to copy exactly those to the DGX).

  python ub_trace_files.py OUT_JSON OUT_DIR TASK SETTING DRAW NAME [NAME ...]
"""
import json
import os
import sys

seen = set()


def hook(ev, args):
    if ev in ("open", "os.listdir", "os.scandir", "glob.glob", "os.symlink", "os.readlink") and args:
        a = args[0]
        if isinstance(a, (str, bytes, os.PathLike)):
            p = os.fsdecode(a)
            if p.startswith("/wd/") or p.startswith("/users/"):
                seen.add((ev, p))


if __name__ == "__main__":
    js, out, task, setting, draw, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:]
    sys.addaudithook(hook)
    import ub_eval
    os.environ["UB_OUT"] = out
    ub_eval.units = lambda tier: [names]
    try:
        ub_eval.main(task, setting, draw, 0, 1, "custom")
    finally:
        mods = sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None)
                       and str(m.__file__).startswith(("/wd/", "/users/"))})
        rec = {"files": sorted({p for e, p in seen if e == "open"}), "dirs": sorted({p for e, p in seen if e != "open"}),
               "modules": mods}
        tmp = js + ".tmp"
        open(tmp, "w").write(json.dumps(rec, indent=1))
        os.replace(tmp, js)
