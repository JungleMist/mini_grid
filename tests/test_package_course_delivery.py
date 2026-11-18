import hashlib
import json
import subprocess
import sys
import zipfile

from src.experiment import ROOT


def test_archive_collision_preserves_existing_files(tmp_path):
    script = tmp_path / "scripts/package_course_delivery.py"
    script.parent.mkdir()
    script.write_bytes((ROOT / "scripts/package_course_delivery.py").read_bytes())
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Test",
                    "-c", "user.email=test@example.org", "commit", "--allow-empty",
                    "-qm", "fixture"], check=True)
    out = tmp_path / "export"
    command = [sys.executable, str(script), "--output-dir", str(out)]
    subprocess.run(command, check=True)
    archive, = out.glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        for name, digest in json.loads((out / "SHA256SUMS.json").read_text()).items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
