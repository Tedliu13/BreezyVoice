"""Use an approved account to call the OpenAI-style speech endpoint over HTTPS."""

import os
from getpass import getpass
from pathlib import Path

import httpx


def main():
    base = os.getenv("BREEZYVOICE_URL", "https://breezyvoice.apps.ncdrcc.com")
    if httpx.URL(base).scheme != "https":
        raise ValueError("BREEZYVOICE_URL must use HTTPS")
    with httpx.Client(base_url=base, headers={"X-BV-Request": "1"}, timeout=900) as client:
        credentials = {"username": input("帳號："), "password": getpass("密碼：")}
        client.post("/auth/login", json=credentials).raise_for_status()
        try:
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "tts-1",
                    "voice": "alloy",
                    "input": "冷氣團南下 北部轉涼白天氣溫降8度",
                },
            )
            response.raise_for_status()
            path = Path(__file__).parent / "results" / "speech.wav"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(response.content)
        finally:
            client.post("/auth/logout", json={}).raise_for_status()


if __name__ == "__main__":
    main()
