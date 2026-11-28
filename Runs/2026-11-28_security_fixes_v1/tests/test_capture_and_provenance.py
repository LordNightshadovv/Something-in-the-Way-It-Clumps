"""S4: capture_environment without shell=True; 08_provenance without hard-coded scratch path and with an offline fallback."""
import ast
import os
import stat
import subprocess
import sys

import pytest

from conftest import PATCHED, ROOT, load_by_path

cap = load_by_path("patched_capture_environment_for_test", PATCHED / "image_probe_v1" / "capture_environment.py")
prov = load_by_path("patched_08_provenance_for_test", PATCHED / "catalogue_rerun_shared_v1" / "08_provenance.py")


def _keywords(path, func_name):
    return [(n.arg, getattr(n.value, "value", None)) for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.keyword) and n.arg == func_name]


def test_no_shell_true_in_the_patched_capture_script_but_present_in_the_original():
    patched = PATCHED / "image_probe_v1" / "capture_environment.py"
    original = ROOT / "Runs" / "2026-11-27_image_probe_v1" / "scripts" / "capture_environment.py"
    assert ("shell", True) in _keywords(original, "shell")
    assert ("shell", True) not in _keywords(patched, "shell")


def test_sh_rejects_shell_strings_and_runs_argument_lists():
    with pytest.raises(TypeError):
        cap.sh("echo hello")
    assert cap.sh([sys.executable, "-c", "print('ok')"]) == "ok"
    assert cap.sh(["definitely-not-a-command-xyz"]).startswith("unavailable:")


def test_interpreter_path_with_spaces_and_ampersand_works(tmp_path):
    weird = tmp_path / "my env & stuff" / "bin"
    weird.mkdir(parents=True)
    wrapper = weird / "python3"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' \"$@\"\n")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    cmd = cap.pip_list_cmd(str(wrapper))
    assert cmd[0] == str(wrapper) and cmd[1:3] == ["-m", "pip"]
    assert cap.sh([str(wrapper), "-c", "print('ran')"]) == "ran"           # a shell string f"{path} -c ..." would have split on the spaces
    assert not str(wrapper).split()[0] == str(wrapper)                      # (the path does contain whitespace)


def test_cpu_and_ram_helpers_do_not_need_a_shell(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test CPU @ 1GHz\nmodel name\t: second\n")
    assert cap.cpu_model(str(info)) == "model name\t: Test CPU @ 1GHz"
    assert cap.cpu_model(str(tmp_path / "missing")).startswith("unavailable")
    assert isinstance(cap.ram_line(), str)


# ---------------------------------------------------------------------------------------------------------------- 08_provenance
def test_no_hard_coded_scratch_path_in_the_patched_08_provenance():
    src = (PATCHED / "catalogue_rerun_shared_v1" / "08_provenance.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    strings = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 400]
    assert not any("/private/tmp/claude-502" in x for x in strings)
    original = (ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "scripts" / "08_provenance.py").read_text()
    assert "/private/tmp/claude-502" in original


def test_probe_export_missing_is_recorded_as_not_checked(tmp_path):
    assert prov.probe_export_hashes(None)["status"] == "not_checked"
    out = prov.probe_export_hashes(tmp_path / "gone")
    assert out["status"] == "not_checked" and "A_brightness.npy" in out["reason"]
    (tmp_path / "A_brightness.npy").write_bytes(b"a")
    assert prov.probe_export_hashes(tmp_path)["status"] == "not_checked"          # one of two files is not enough
    (tmp_path / "B_brightness.npy").write_bytes(b"b")
    got = prov.probe_export_hashes(tmp_path)
    assert got["status"] == "checked" and len(got["hashes"]["A_brightness.npy"]) == 64


def test_pt10_check_is_off_by_default_and_never_calls_ssh():
    def runner(*a, **k):
        raise AssertionError("ssh must not be called")

    out = prov.pt10_hashes(False, runner=runner)
    assert out["status"] == "not_checked" and "--check-pt10" in out["reason"]


@pytest.mark.parametrize("exc", [OSError("no such host"), subprocess.TimeoutExpired("ssh", 5), subprocess.SubprocessError("boom")])
def test_pt10_failures_become_not_checked_instead_of_crashing(exc):
    def runner(*a, **k):
        raise exc

    out = prov.pt10_hashes(True, runner=runner)
    assert out["status"] == "not_checked" and "ssh failed" in out["reason"]


def test_pt10_offline_exit_status_and_empty_output_are_not_checked():
    class Done:
        def __init__(self, rc, out="", err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    assert prov.pt10_hashes(True, runner=lambda *a, **k: Done(255, "", "ssh: Could not resolve hostname"))["status"] == "not_checked"
    assert prov.pt10_hashes(True, runner=lambda *a, **k: Done(0, "garbage\n"))["status"] == "not_checked"


def test_pt10_success_parses_hashes_and_uses_a_list_without_a_local_shell():
    seen = {}

    class Done:
        returncode = 0
        stderr = ""
        stdout = ("a" * 64 + "  scripts/01_define_shared.py\n" + "b" * 64 + "  frozen/model.py\nLinux 6.1 x86_64\nPython 3.10.12\n")

    def runner(cmd, **k):
        seen["cmd"], seen["kw"] = cmd, k
        return Done()

    out = prov.pt10_hashes(True, host="pt10", runner=runner)
    assert out["status"] == "checked" and out["hashes"]["frozen/model.py"] == "b" * 64 and out["uname"] == "Linux 6.1 x86_64"
    assert isinstance(seen["cmd"], list) and seen["cmd"][0] == "ssh" and "shell" not in seen["kw"]
