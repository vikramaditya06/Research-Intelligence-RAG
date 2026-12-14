"""Static deployment checks; these do not substitute for a Docker build."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_compose_defines_healthy_database_api_and_frontend_dependencies():
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"db", "api", "frontend"} <= set(services)
    assert services["db"]["healthcheck"]
    assert services["api"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert services["frontend"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "alembic upgrade head" in services["api"]["command"]
    assert "hf_cache" in compose["volumes"]
    assert services["api"]["restart"] == "unless-stopped"
    assert services["frontend"]["restart"] == "unless-stopped"
    assert services["db"]["ports"] == ["${HOST_BIND_ADDRESS:-127.0.0.1}:5432:5432"]
    assert services["api"]["ports"] == ["${HOST_BIND_ADDRESS:-127.0.0.1}:8000:8000"]
    assert services["frontend"]["ports"] == ["${HOST_BIND_ADDRESS:-127.0.0.1}:8501:8501"]


def test_docker_api_image_includes_tesseract_for_optional_ocr():
    dockerfile = (PROJECT_ROOT / "Dockerfile.api").read_text(encoding="utf-8")
    assert "tesseract-ocr" in dockerfile
    assert "requirements.txt" in dockerfile


def test_environment_template_has_no_real_credentials():
    env_text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=" in env_text
    assert "GEMINI_API_KEY=" in env_text
    assert "OPENAI_API_KEY=sk-" not in env_text
    assert "GEMINI_API_KEY=AIza" not in env_text
