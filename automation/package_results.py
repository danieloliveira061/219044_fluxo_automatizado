#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Executa o protocolo de modelagem e organiza os artefatos por execucao.

Uso:
  python3 automation/package_results.py --project-dir . [--skip-models]

Saidas:
  results/run_models_results.json          (metricas detalhadas)
  reports/model_performance/*              (relatorio, figuras, analise estatistica)
  reports/daily/<YYYY-MM-DD_HHMM>/*        (copia organizada da execucao)
  reports/daily/<YYYY-MM-DD_HHMM>.zip      (pacote pronto para anexar em e-mail)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"Falha (codigo {result.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-dir", default=".", help="Raiz do projeto")
    parser.add_argument("--skip-models", action="store_true", help="Reutiliza resultados existentes")
    parser.add_argument("--stamp", default=None, help="Rotulo da execucao (padrao: data e hora atuais)")
    args = parser.parse_args()

    project = Path(args.project_dir).expanduser().resolve()
    python = sys.executable or "python3"
    stamp = args.stamp or datetime.now().strftime("%Y-%m-%d_%H%M")

    results_json = project / "results" / "run_models_results.json"
    if not args.skip_models:
        run([python, "run_models.py", "--data", "data/data.csv",
             "--output", "results/run_models_results.json"], project)
    elif not results_json.exists():
        raise SystemExit("--skip-models exige results/run_models_results.json existente.")

    run([python, "report_performance.py", "--input", "results/run_models_results.json",
         "--output-dir", "reports/model_performance"], project)

    daily_dir = project / "reports" / "daily" / stamp
    if daily_dir.exists():
        shutil.rmtree(daily_dir)
    daily_dir.mkdir(parents=True)

    for item in (project / "reports" / "model_performance").iterdir():
        target = daily_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    shutil.copy2(results_json, daily_dir / "run_models_results.json")

    metadata = project / "data" / "dataset_metadata.json"
    if metadata.exists():
        shutil.copy2(metadata, daily_dir / "dataset_metadata.json")

    summary = {
        "stamp": stamp,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_metadata": json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else None,
        "results_json": "run_models_results.json",
        "report": "relatorio_desempenho.md",
        "figures": sorted(p.name for p in (daily_dir / "figures").glob("*.png")) if (daily_dir / "figures").exists() else [],
    }
    (daily_dir / "execution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    zip_path = project / "reports" / "daily" / f"{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(daily_dir.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(daily_dir.parent))
    print(f"OK: {daily_dir}")
    print(f"OK: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
