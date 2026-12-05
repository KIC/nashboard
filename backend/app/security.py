import hmac

from fastapi import Header, HTTPException

from app.config import get_settings


def require_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
    """Block public triggering of paid/LLM endpoints unless a valid ADMIN_API_TOKEN is presented."""
    expected = get_settings().admin_api_token.strip()
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="Manual triggering is disabled in public scheduled-only mode.",
        )
    if not x_admin_token or not hmac.compare_digest(x_admin_token.strip(), expected):
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing X-Admin-Token.",
        )
