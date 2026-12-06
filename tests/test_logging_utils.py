import hashlib

from src.logging_utils import Manifest, fingerprint


def test_fingerprint_hashes_entire_file(tmp_path):
    payload = b"a" * (1024 * 1024) + b"middle-content" + b"z" * (1024 * 1024)
    path = tmp_path / "input.bin"
    path.write_bytes(payload)

    result = fingerprint(path)

    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["bytes"] == len(payload)


def test_dvc_stage_manifest_is_deterministic(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    manifest = Manifest(tmp_path / "manifests", "configs/params.sample.yaml")

    target = manifest.write_stage("tabular", [source], {"rows": 1})
    first = target.read_bytes()
    manifest.write_stage("tabular", [source], {"rows": 1})

    assert target.read_bytes() == first
    assert b"started_at" not in first
    assert hashlib.sha256(source.read_bytes()).hexdigest().encode() in first
