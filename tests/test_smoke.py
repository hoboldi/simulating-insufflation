import insufflation
from insufflation import paths


def test_package_imports():
    assert insufflation.__doc__


def test_data_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("INSUFFLATION_DATA_ROOT", str(tmp_path))
    assert paths.data_root() == tmp_path
