import asyncio
import base64
import io
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from PIL import Image

from .config import Settings


def decode_image(encoded: str, settings: Settings) -> tuple[str, int]:
    if len(encoded) > ((settings.max_image_bytes + 2) // 3) * 4:
        raise HTTPException(413, "Image payload too large")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise HTTPException(400, "Invalid image payload") from exc
    return _normalize_image(payload, settings)


def _normalize_image(payload: bytes | bytearray, settings: Settings) -> tuple[str, int]:
    if len(payload) > settings.max_image_bytes:
        raise HTTPException(413, "Image payload too large")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            pixels = source.width * source.height
            if pixels > settings.max_image_pixels:
                raise HTTPException(413, "Decoded image exceeds pixel limit")
            image = source.convert("RGB")
            if min(image.size) < 28:
                padded = Image.new("RGB", (max(28, image.width), max(28, image.height)), "white")
                padded.paste(
                    image, ((padded.width - image.width) // 2, (padded.height - image.height) // 2)
                )
                image = padded
            output = io.BytesIO()
            image.save(output, format="JPEG")
            return base64.b64encode(output.getvalue()).decode(), pixels
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Decoded image exceeds pixel limit") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(400, "Invalid image payload") from exc


async def load_image(url: str, settings: Settings, client: httpx.AsyncClient):
    if url.startswith("data:image/"):
        header, separator, encoded = url.partition(",")
        if not separator or not header.endswith(";base64"):
            raise HTTPException(400, "Expected a Base64 image data URL")
        return await asyncio.to_thread(decode_image, encoded, settings)

    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.hostname.lower() not in settings.image_allowed_hosts
        or parsed.username
        or parsed.password
    ):
        raise HTTPException(400, "Remote image host is not allowed; use a Base64 data URL")
    try:
        async with client.stream("GET", url, timeout=20, follow_redirects=False) as response:
            if response.status_code != 200:
                raise HTTPException(400, "Image download failed (redirects are disabled)")
            payload = bytearray()
            async for chunk in response.aiter_bytes():
                if len(payload) + len(chunk) > settings.max_image_bytes:
                    raise HTTPException(413, "Image payload too large")
                payload.extend(chunk)
    except httpx.HTTPError as exc:
        raise HTTPException(400, "Image download failed") from exc
    return await asyncio.to_thread(_normalize_image, payload, settings)
