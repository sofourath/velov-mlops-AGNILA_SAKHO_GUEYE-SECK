import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ecs_templates_are_valid_and_restrict_model_access():
    task_policy = json.loads((ROOT / "deploy/ecs/task-policy.json").read_text(encoding="utf-8"))
    taskdef = json.loads((ROOT / "deploy/ecs/taskdef.json").read_text(encoding="utf-8"))

    statements = task_policy["Statement"]
    assert statements[0]["Action"] == ["s3:GetObject"]
    assert statements[0]["Resource"] == "arn:aws:s3:::${BUCKET}/models/*"
    assert statements[1]["Action"] == ["s3:ListBucket"]
    assert taskdef["cpu"] == "512"
    assert taskdef["memory"] == "1024"
    assert taskdef["runtimePlatform"]["cpuArchitecture"] == "X86_64"
    assert taskdef["containerDefinitions"][0]["portMappings"][0]["containerPort"] == 8000


def test_s3_model_uri_requires_a_versioned_prefix(monkeypatch, tmp_path):
    from velov.api.main import load_model

    monkeypatch.setenv("MODEL_URI", "s3://velov-models-b01/models/latest")
    try:
        load_model(tmp_path)
    except ValueError as exc:
        assert "préfixe versionné" in str(exc)
    else:
        raise AssertionError("MODEL_URI non versionné accepté")
