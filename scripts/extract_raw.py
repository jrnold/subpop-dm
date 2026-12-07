"""Unpack the raw survey downloads into the layout SubPOP's scripts expect.

Reads data/raw/{pew,gss,subpop-repo} and rewrites data/interim/subpop/ in full:

    subpop-train/ATP W{n}.sav       one per Pew ATP wave zip
    subpop-eval/GSS2022.dta
    subpop-eval/processed/refined_qkey_dict.json
    opinionqa/processed/{opinionqa.csv,refined_qkey_dict.json}
    subpopulation_metadata/...      copied from the SubPOP repo
"""

import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim" / "subpop"


def extract_member(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)

    waves = []
    for zpath in sorted((RAW / "pew").glob("W*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            savs = [
                m
                for m in zf.namelist()
                if m.lower().endswith(".sav") and not m.startswith("__MACOSX/")
            ]
            if len(savs) != 1:
                raise ValueError(f"{zpath.name}: expected one .sav, found {savs}")
            # Normalize names such as "ATP W108 .sav" to "ATP W108.sav".
            wave = int(re.search(r"W(\d+)", Path(savs[0]).name).group(1))
            extract_member(zf, savs[0], OUT / "subpop-train" / f"ATP W{wave}.sav")
            waves.append(wave)
    if len(set(waves)) != len(waves):
        raise ValueError(f"duplicate waves: {sorted(waves)}")

    with zipfile.ZipFile(RAW / "gss" / "2022_stata.zip") as zf:
        extract_member(zf, "2022/GSS2022.dta", OUT / "subpop-eval" / "GSS2022.dta")

    repo = RAW / "subpop-repo"
    for path in repo.rglob("*"):
        if path.is_file() and path.name != "COMMIT":
            dest = OUT / path.relative_to(repo)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)

    print(f"extracted {len(waves)} ATP waves: {sorted(waves)}")


if __name__ == "__main__":
    main()
