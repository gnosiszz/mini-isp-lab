"""Package only this experimental revision and its results, excluding binaries."""
from pathlib import Path
import hashlib
import json
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parent

def run():
    names=["mini_isp/v42.py","tests/test_v42.py","tests/test_v42_math.py","study_v42.py","study_v42_probe.py","study_v42_legacy.py","study_v42_points.py","study_v42_reference.py","study_v42_ref_compare.py","sony_v42.py","summarize_v42.py","package_v42.py"]
    files=[ROOT/name for name in names]
    for folder in ("docs/v42","docs/v42-development","docs/v42-points","docs/v42-reference"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix.lower() not in (".exe",".o",".obj",".pyc",".tmp"))
    for p in files:
        assert p.is_file() and p.stat().st_size>0,p
        if p.suffix.lower()==".png":
            with Image.open(p) as im: im.verify()
    dest=ROOT/"docs/v42-experiment-bundle.zip"
    assert not dest.exists(), "Do not overwrite a previous delivery archive"
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)): z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        print(json.dumps(dict(path=str(dest),files=len(z.namelist()),bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2))

if __name__=="__main__": run()
