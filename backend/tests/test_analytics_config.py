from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import (
    Settings,
    load_analytics_config,
    load_legal_config,
    sanitize_ga_measurement_id,
)
from app.main import app


def test_sanitize_ga_measurement_id():
    assert sanitize_ga_measurement_id("G-ABC1234567") == "G-ABC1234567"
    assert sanitize_ga_measurement_id("  G-XY987654  ") == "G-XY987654"
    assert sanitize_ga_measurement_id("GTM-5GQHQQVK") == "GTM-5GQHQQVK"
    assert sanitize_ga_measurement_id("GT-ABC12345") == "GT-ABC12345"
    assert sanitize_ga_measurement_id("") == ""
    assert sanitize_ga_measurement_id("   ") == ""
    assert sanitize_ga_measurement_id(None) == ""
    assert sanitize_ga_measurement_id("UA-12345-1") == ""
    assert sanitize_ga_measurement_id('G-12345"><script>') == ""
    assert sanitize_ga_measurement_id("G-12") == ""


def test_load_analytics_config_yaml_and_env_fallback(tmp_path: Path):
    cfg_file = tmp_path / "analytics.yaml"
    cfg_file.write_text(
        "enabled: true\nga_measurement_id: G-YAML123456\n",
        encoding="utf-8",
    )
    settings = Settings(
        analytics_config_path=str(cfg_file),
        ga_measurement_id="G-ENV9999999",
    )
    cfg = load_analytics_config(settings)
    assert cfg.enabled is True
    assert cfg.ga_measurement_id == "G-YAML123456"

    # Empty YAML measurement ID falls back to env setting
    cfg_file.write_text('enabled: true\nga_measurement_id: ""\n', encoding="utf-8")
    cfg = load_analytics_config(settings)
    assert cfg.enabled is True
    assert cfg.ga_measurement_id == "G-ENV9999999"

    # Disabled in YAML clears measurement ID even if env setting is configured
    cfg_file.write_text(
        "enabled: false\nga_measurement_id: G-YAML123456\n",
        encoding="utf-8",
    )
    cfg = load_analytics_config(settings)
    assert cfg.enabled is False
    assert cfg.ga_measurement_id == ""


def test_load_analytics_config_missing_file_uses_settings(tmp_path: Path):
    missing_file = tmp_path / "missing-analytics.yaml"
    settings = Settings(
        analytics_config_path=str(missing_file),
        ga_measurement_id="G-FALLBACK12",
    )
    with patch.object(Settings, "_resolve_config_path", return_value=missing_file):
        cfg = load_analytics_config(settings)
    assert cfg.enabled is True
    assert cfg.ga_measurement_id == "G-FALLBACK12"


def test_api_analytics_config_endpoint(tmp_path: Path):
    cfg_file = tmp_path / "analytics.yaml"
    client = TestClient(app)

    # Enabled + configured
    cfg_file.write_text("enabled: true\nga_measurement_id: G-TEST123456\n", encoding="utf-8")
    settings_configured = Settings(analytics_config_path=str(cfg_file))
    with patch("app.main.get_settings", return_value=settings_configured):
        resp = client.get("/api/analytics/config")
    assert resp.status_code == 200
    assert resp.json() == {"enabled": True, "ga_measurement_id": "G-TEST123456"}

    # Enabled + unconfigured
    cfg_file.write_text('enabled: true\nga_measurement_id: ""\n', encoding="utf-8")
    settings_unconfigured = Settings(analytics_config_path=str(cfg_file), ga_measurement_id="")
    with patch("app.main.get_settings", return_value=settings_unconfigured):
        resp = client.get("/api/analytics/config")
    assert resp.status_code == 200
    assert resp.json() == {"enabled": True, "ga_measurement_id": None}

    # Disabled
    cfg_file.write_text("enabled: false\nga_measurement_id: G-TEST123456\n", encoding="utf-8")
    settings_disabled = Settings(
        analytics_config_path=str(cfg_file),
        ga_measurement_id="G-ENV9999999",
    )
    with patch("app.main.get_settings", return_value=settings_disabled):
        resp = client.get("/api/analytics/config")
    assert resp.status_code == 200
    assert resp.json() == {"enabled": False, "ga_measurement_id": None}


def test_load_legal_config_and_endpoint(tmp_path: Path):
    cfg_file = tmp_path / "legal.yaml"
    cfg_file.write_text(
        'enabled: true\noperator_name: "Ada Lovelace"\nlocation: "Zurich, Switzerland"\ncontact_email: "ada@example.ch"\n',
        encoding="utf-8",
    )
    settings = Settings(legal_config_path=str(cfg_file))
    cfg = load_legal_config(settings)
    assert cfg.enabled is True
    assert cfg.operator_name == "Ada Lovelace"
    assert cfg.location == "Zurich, Switzerland"
    assert cfg.contact_email == "ada@example.ch"

    # Disabled in YAML
    cfg_file.write_text("enabled: false\n", encoding="utf-8")
    cfg_disabled = load_legal_config(settings)
    assert cfg_disabled.enabled is False
    assert cfg_disabled.location == "Switzerland"

    # Missing file falls back to defaults
    missing_file = tmp_path / "missing-legal.yaml"
    missing_settings = Settings(legal_config_path=str(missing_file))
    with patch.object(Settings, "_resolve_config_path", return_value=missing_file):
        cfg_missing = load_legal_config(missing_settings)
    assert cfg_missing.enabled is True
    assert cfg_missing.operator_name == ""
    assert cfg_missing.location == "Switzerland"
    assert cfg_missing.contact_email == ""

    # API endpoint
    cfg_file.write_text(
        'enabled: true\noperator_name: ""\nlocation: "Switzerland"\ncontact_email: ""\n',
        encoding="utf-8",
    )
    client = TestClient(app)
    with patch("app.main.get_settings", return_value=settings):
        resp = client.get("/api/legal/config")
    assert resp.status_code == 200
    assert resp.json() == {
        "enabled": True,
        "operator_name": "",
        "location": "Switzerland",
        "contact_email": "",
    }
