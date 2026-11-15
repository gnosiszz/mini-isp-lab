"""Works with a regular venv or the workspace's optional isolated .deps folder."""
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
if (ROOT/".deps").is_dir() and sys.version_info[:2]==(3,13) and sys.prefix==sys.base_prefix:
    sys.path.insert(0,str(ROOT/".deps"))
os.chdir(ROOT)

if __name__=="__main__":
    command=sys.argv[1] if len(sys.argv)>1 else "app"
    rest=sys.argv[2:]
    if command=="app":
        sys.argv=["streamlit","run",str(ROOT/"app.py"),"--global.developmentMode=false","--server.address=127.0.0.1",
                  "--server.port=8517","--server.headless=true","--browser.gatherUsageStats=false",*rest]
        runpy.run_module("streamlit",run_name="__main__")
    elif command in ("train","report"):
        sys.argv=[command,*rest]
        runpy.run_path(str(ROOT/("train.py" if command=="train" else "report.py")),run_name="__main__")
    elif command=="test":
        import pytest
        targets=rest if any(not arg.startswith("-") for arg in rest) else ["tests",*rest]
        raise SystemExit(pytest.main(["-q",*targets]))
    else:
        raise SystemExit("Usage: python run.py [app|train|report|test]")
