from pathlib import Path


CONFIG_DIR = "configs"
CONFIG_FILES = {
    "config.json",
    "cnn.json",
    "cnn_mean.json",
    "transformer.json",
    "mfd.json",
    "backtest.json",
}


def config_base(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.name in CONFIG_FILES and path.parent.name == CONFIG_DIR:
        return path.parent.parent
    return path.parent


def config_path(root: str | Path, name: str) -> Path:
    root = Path(root).expanduser().resolve()
    if root.name == CONFIG_DIR:
        return root / name
    packaged = root / CONFIG_DIR / name
    if packaged.exists():
        return packaged
    return root / name


def default_config(package_file: str | Path, name: str) -> Path:
    return config_path(Path(package_file).resolve().parent, name)
