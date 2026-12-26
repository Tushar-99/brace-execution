"""PLAN_V6 amendment 4: check a rebuilt deep book on the shared folder from a node that did not write it (so nothing is
served from that node's page cache): read it back against the registered events and, if the rebuild recorded a sha256
of the checked local book, compare the copy's sha256 with it.

  python ub_verify_copy.py BOOK EVENTS OUT_JSON [COMPARE_JSON]      exit 0 iff the read-back passes (and the sha256 matches)
"""
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path


def main(book, events, out, compare=None):
    res = {"book": book, "events": events, "host": socket.gethostname(), "time": time.strftime("%F %T")}
    if compare:
        exp = json.loads(Path(compare).read_text()).get("sha256")
        h = hashlib.sha256()
        with open(book, "rb") as f:
            for b in iter(lambda: f.read(1 << 26), b""):
                h.update(b)
        res.update(sha256=h.hexdigest(), sha256_expected=exp, sha256_match=bool(exp) and h.hexdigest() == exp)
    rbj = str(Path(out).with_suffix("")) + "_readback.json"
    rb = subprocess.run([sys.executable, "ub_readback.py", book, events, rbj], capture_output=True, text=True)
    res["readback"] = json.loads(Path(rbj).read_text())
    res["pass"] = bool(rb.returncode == 0 and res["readback"]["pass"] and res.get("sha256_match", True))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("book", "host", "pass")} | {"sha256_match": res.get("sha256_match")}), flush=True)
    sys.exit(0 if res["pass"] else 2)


if __name__ == "__main__":
    main(*sys.argv[1:5])
