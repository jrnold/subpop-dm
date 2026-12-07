"""Project paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDINAL_SETS = ROOT / "ordinal_sets.yaml"
NEAR_DUPLICATES = ROOT / "near_duplicates.yaml"
DATA = ROOT / "data"
INTERIM = DATA / "interim"
SUBPOP = INTERIM / "subpop"
ATP_DIR = SUBPOP / "subpop-train"
GSS_FILE = SUBPOP / "subpop-eval" / "GSS2022.dta"
GSS_REFINED = SUBPOP / "subpop-eval" / "processed" / "refined_qkey_dict.json"
SUBPOP_TRAIN_QKEYS = SUBPOP / "subpop-train" / "subpop-train_parsed-qkeys.json"
PROCESSED = DATA / "processed"
BOOTSTRAP = INTERIM / "bootstrap"
RESULTS = ROOT / "results"


def atp_file(wave: int) -> Path:
    return ATP_DIR / f"ATP W{wave}.sav"


def atp_waves() -> list[int]:
    waves = [int(p.stem.removeprefix("ATP W")) for p in ATP_DIR.glob("ATP W*.sav")]
    return sorted(waves)
