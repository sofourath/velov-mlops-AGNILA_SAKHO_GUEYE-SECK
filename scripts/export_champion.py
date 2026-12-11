from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from velov.features import FEATURES
from velov.train import sha256_of


def export_champion(
    output_dir: Path = Path("export/champion"),
    model_name: str = "velov-availability",
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Le dossier de sortie existe déjà: {output_dir}")

    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, "champion")

    with tempfile.TemporaryDirectory(prefix="velov-champion-") as temporary_dir:
        temporary_path = Path(temporary_dir)
        downloaded_model = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{model_name}/{version.version}",
                dst_path=str(temporary_path / "model"),
            )
        )
        downloaded_metadata = Path(
            client.download_artifacts(
                version.run_id,
                "package/metadata.json",
                dst_path=str(temporary_path / "package"),
            )
        )
        metadata = json.loads(downloaded_metadata.read_text(encoding="utf-8"))
        if not (downloaded_model / "MLmodel").is_file():
            raise RuntimeError(f"Artefact MLflow invalide: {downloaded_model / 'MLmodel'} absent")
        if metadata.get("features") != FEATURES:
            raise RuntimeError("Les features du champion ne correspondent pas au contrat de l'API")
        if not metadata.get("data_path"):
            raise RuntimeError("Les métadonnées du champion ne déclarent pas data_path")

        model_files = {
            path.relative_to(downloaded_model).as_posix(): sha256_of(path)
            for path in sorted(downloaded_model.rglob("*"))
            if path.is_file()
        }
        if not model_files:
            raise RuntimeError("L'artefact MLflow du champion est vide")

        output_dir.mkdir(parents=True)
        for source in downloaded_model.iterdir():
            destination = output_dir / source.name
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        metadata["training_model_version"] = metadata["model_version"]
        metadata["model_version"] = str(version.version)
        metadata["registered_model_name"] = model_name
        metadata["registered_version"] = str(version.version)
        metadata["source_run_id"] = version.run_id
        metadata["exported_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        metadata["artifact_manifest"] = model_files
        metadata["artifact_manifest_sha256"] = hashlib.sha256(
            json.dumps(model_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "model_name": model_name,
        "model_version": str(version.version),
        "output_dir": str(output_dir),
        "files": len(model_files) + 1,
        "artifact_manifest_sha256": metadata["artifact_manifest_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporte le modèle MLflow portant l'alias champion.")
    parser.add_argument("--model-name", default="velov-availability")
    parser.add_argument("--out", type=Path, default=Path("export/champion"))
    args = parser.parse_args()
    print(json.dumps(export_champion(args.out, args.model_name), indent=2))


if __name__ == "__main__":
    main()
