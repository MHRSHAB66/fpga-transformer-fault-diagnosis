"""Phase-2 tests (host only; hardware is never touched here)."""
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
BOARD = REPO / "tools" / "end_to_end_rt_tail_latency" / "board"
C_SRC = BOARD / "e2e_native.c"
PY_SRV = BOARD / "native_server.py"
CPP = REPO / "tools" / "end_to_end_rt_tail_latency" / "pc_native" / "rt_client.cpp"

C2CTYPES = {"int": "c_int", "uint32_t": "c_uint32", "uint16_t": "c_uint16", "double": "c_double",
            "int32_t *": "c_void_p", "volatile uint32_t *": "c_void_p"}


def c_struct_fields():
    body = re.search(r"struct cfg \{(.*?)\};", C_SRC.read_text(), re.S).group(1)
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    fields = []
    for stmt in body.split(";"):
        stmt = " ".join(stmt.split())
        if not stmt:
            continue
        m = re.match(r"((?:volatile )?(?:int32_t|uint32_t|uint16_t|double|int))\s*(\*?)\s*(.*)", stmt)
        assert m, repr(stmt)
        base, star, names = m.group(1), m.group(2), m.group(3)
        for part in names.split(","):
            part = part.strip()
            ptr = star or part.startswith("*")
            name = part.lstrip("*").strip()
            fields.append((name, C2CTYPES[base + (" *" if ptr else "")]))
    return fields


def py_struct_fields():
    tree = ast.parse(PY_SRV.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Cfg":
            for st in node.body:
                if isinstance(st, ast.Assign) and st.targets[0].id == "_fields_":
                    return [(e.elts[0].value, e.elts[1].attr) for e in st.value.elts]
    raise AssertionError("Cfg not found")


def test_ctypes_struct_matches_c_struct_field_by_field():
    assert c_struct_fields() == py_struct_fields()


def test_board_wrapper_is_python36_compatible():
    src = PY_SRV.read_text()
    ast.parse(src)
    assert ":=" not in src and "dataclass" not in src and "from __future__ import annotations" not in src
    assert not re.search(r"(?<![\w])f[\"']", src)          # no f-strings needed; 3.6 has them, keep it plain


def test_native_loop_has_no_device_access_and_bounded_waits():
    src = re.sub(r"/\*.*?\*/", "", C_SRC.read_text(), flags=re.S)
    assert "/dev/mem" not in src and "mmap(" not in src and "open(" not in src
    assert src.count("dma_timeout_s") >= 2                 # both DMA waits are bounded
    assert "ppoll(" in src                                 # idle time is spent blocked


def test_result_record_layout_is_shared():
    from tools.end_to_end_rt_optimization.analyze import RES
    assert RES.size == 89
    assert "#define RES_SIZE 89" in C_SRC.read_text()
    assert "RES_SIZE = 4 + 4 + 1 + 1 + 1 + 8 + 64 + 4 + 2" in CPP.read_text()
    srv_cols = re.search(r"COLS = \[(.*?)\]", PY_SRV.read_text(), re.S).group(1)
    assert srv_cols.count('"') // 2 == 20 and "#define NCOL 20" in C_SRC.read_text()


def test_oneway_relative_removes_offset_and_drift():
    from tools.end_to_end_rt_tail_latency.analyze_tail import oneway_relative
    rng = np.random.default_rng(0)
    t = np.arange(20000) * 0.02048
    true = 0.0003 + rng.exponential(0.00005, t.size)
    true[5000] += 0.012                                   # one 12 ms excess
    x = 123.456 + 6e-6 * t + true                         # unknown offset + 6 ppm rate difference
    r, slope = oneway_relative(x, t)
    assert abs(slope - 6e-6) < 1e-6
    assert 11.5 < r[5000] < 12.5 and np.percentile(r, 99) < 0.5


@pytest.mark.skipif(shutil.which("wsl") is None, reason="no WSL / Linux test environment")
def test_native_loop_end_to_end_in_linux_simulation():
    r = subprocess.run(["wsl", "-d", "Ubuntu-20.04", "-e", "sh", "-c",
                        "cd /mnt/g/aut/project/fpga_fault_diagnosis && python3 "
                        "tests/end_to_end_rt_tail_latency/wsl_native_sim_test.py"],
                       capture_output=True, timeout=600)
    out = r.stdout.decode(errors="replace").replace("\0", "")
    if "No such file" in out or r.returncode not in (0, 1):
        pytest.skip("Linux simulation environment unavailable: " + out[-200:])
    assert r.returncode == 0 and "ALL OK" in out, out[-1500:]
