"""Tiny HTTP helper shared by the game sources."""

import time

import requests

# Lichess rejects requests without a descriptive User-Agent (returns 404),
# and Chess.com asks for one too.
USER_AGENT = "openingsim/0.1 (personal chess opening research tool)"


class SourceError(Exception):
    """Raised for user-facing problems (unknown user, API down, ...)."""


def get(url: str, *, params=None, headers=None, stream=False, retries=3) -> requests.Response:
    """GET with a proper User-Agent, waiting and retrying when rate limited (HTTP 429)."""
    all_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    for _ in range(retries):
        resp = requests.get(url, params=params, headers=all_headers, stream=stream, timeout=60)
        if resp.status_code == 429:
            time.sleep(60)  # both APIs ask clients to back off for a minute
            continue
        if resp.status_code == 404:
            raise SourceError(f"Not found: {url} (check the username)")
        resp.raise_for_status()
        return resp
    raise SourceError(f"Still rate limited after {retries} tries: {url}")
