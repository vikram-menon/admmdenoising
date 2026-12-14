"""Isolated E07 job and persistent verified receipts on the workstation."""

import json
import time
from pathlib import Path

from .plan import (
    ART,
    OUT,
    C,
    checkpoint,
    immutable,
    now,
    read_json,
    require,
    sha256,
    write_json,
)

ENV = dict(
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    PYTHONUNBUFFERED="1",
    PYTHONHASHSEED="74007",
)


def launch(t, kind, params):
    """Launch an isolated task on the verified active session."""
    session = read_json(t.LOG)
    assert t.active() == session["endpoint"] and checkpoint()["work_seconds"] > 0
    for rel, h in session["source"]["files"].items():
        if rel.startswith("admmdenoising/"):
            require(Path("src") / rel, h)
    spec = {**session["source"]["files"], **session["assets"]["files"]}
    code = f"""
from pathlib import Path
os.chdir({t.HOME!r})
if 'e07_process' in globals() and e07_process.poll() is None:
    raise RuntimeError("E07 still running")
for fn,h in {spec!r}.items():
    assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==h,fn
params={params!r}
job_path=Path("job.json")
job_path.write_text(json.dumps(params))
e07_log=open('worker.log','w')
e07_process=subprocess.Popen([sys.executable,'-u','-m','admmdenoising.studies.rendering_cost.worker',{kind!r}],
    env=dict(os.environ,**{ENV!r}), stdout=e07_log,stderr=subprocess.STDOUT)
print('E07_RESULT',json.dumps(dict(pid=e07_process.pid)))
"""
    result = t.remote_json(code)
    name = f"{kind}-{result['pid']}"
    write_json(
        OUT / "launches" / (name + ".json"),
        dict(
            utc=now(),
            name=name,
            params=params,
            files=spec,
            environment=ENV,
            endpoint=session["endpoint"],
            controller=sha256(Path(__file__)),
        ),
    )
    print(now(), name, flush=True)


def status(t, tail=1200):
    """Read remote progress and the requested tail of its worker log."""
    return t.remote_json(f"""
from pathlib import Path
os.chdir({t.HOME!r})
def load_if(p):
    return json.loads(p.read_text()) if p.exists() else None
code=e07_process.poll() if 'e07_process' in globals() else 'kernel reconnected'
print("E07_RESULT",json.dumps(dict(exit=code,record=load_if(Path('progress.json')),
    log=Path('worker.log').read_text(errors='replace')[-{tail}:],
    receipts={{p.name.split('.')[0]:load_if(p) for p in Path('.').glob('*.receipt.json')}})))
""")


def retrieve(t, item):
    """Reassemble a named measurement archive and verify it before acceptance."""
    from concurrent.futures import ThreadPoolExecutor

    f = item["file"]
    assert Path(f).name == f and f.endswith(".npz")
    dest = ART / "exports" / f
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        require(dest, item["sha256"])
        return dest
    pending = dest.with_suffix(".pending.npz")
    remote = t.HOME + "/" + f
    try:
        t.call("download", remote, pending, timeout=300)
        require(pending, item["sha256"])
    except Exception:
        size = 10 * 1024 * 1024
        # Round up so the final transfer includes any partial chunk.
        n = (item["bytes"] + size - 1) // size
        t.remote_json(f"""
with open({remote!r},'rb') as src:
    for j in range({n}):
        pathlib.Path({remote!r}+str(j)).write_bytes(src.read({size}))
print('E07_RESULT',json.dumps(True))
""")

        def get(i):
            """Retrieve one numbered part into the local artifact folder."""
            p = ART / (f + ".part" + str(i))
            t.call("download", remote + str(i), p)
            return p

        with pending.open("wb") as stream, ThreadPoolExecutor(max_workers=2) as ex:
            for part in ex.map(get, range(n)):
                stream.write(part.read_bytes())
    require(pending, item["sha256"])
    assert pending.stat().st_size == item["bytes"]
    pending.replace(dest)
    return dest


def dispatch(t, action):
    """Route pilot, monitoring and batch actions to the current session."""
    if action == "pilot":
        launch(t, "pilot", {})
        return
    if action == "watch":
        print(status(t, 2200))
        return
    if action == "fetch-pilot":
        s = status(t, 2000)
        print(s["exit"], s["log"])
        if s["exit"] == 0:
            item = s["receipts"]["pilot"]
            print(retrieve(t, item))
            immutable(OUT / "pilot-receipt.json", item)
        return
    from .blocks import operate

    operate(t, action)
