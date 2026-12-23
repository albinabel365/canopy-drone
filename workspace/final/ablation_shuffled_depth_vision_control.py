"""ABLATION shuffled_depth_vision_control: OCC_SHUF=1: O receives another drone's depth at inference (vision-effect control).
Minimal change vs final agent.py: only the environment switches below differ; agent code is the identical agent.py.
"""
import os, importlib.util
_ENV = {'OCC_ON': '1', 'OCC_MARK': '0', 'OCC_BONUS': '1', 'OCC_SHUF': '1', 'C3_MODE': 'main'}
os.environ.update(_ENV)  # agent.py (final) re-pins only keys it hard-sets, so load a source-identical copy below
_here = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(_here, "agent.py"), encoding="utf-8").read()
# strip the final-config pinning block (first 6 lines: 2 comment, import, for, body... ) so the env above wins
_marker = "    _os.environ[_k] = _v\n"
_src = _src.split(_marker, 1)[1]
_mod = type(os)("final_agent_body"); _mod.__file__ = os.path.join(_here, "agent.py")
exec(compile(_src, _mod.__file__, "exec"), _mod.__dict__)
make_agent = _mod.make_agent
