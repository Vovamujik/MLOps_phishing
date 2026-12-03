"""Чтение картинок пользователя: формат по байтам, структурный результат, лимиты."""

import json

import pytest

from mlops_phishing.agent.intake import (
    READ_FAILED_SUMMARY,
    ImageIntake,
    IntakeFindings,
    detect_mime,
)

from .agent_fakes import ScriptedModel, reply

PNG = b"\x89PNG\r\n\x1a\n" + b"data"
JPEG = b"\xff\xd8\xff\xe0" + b"data"
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "


@pytest.mark.parametrize(
    ("data", "mime"),
    [(PNG, "image/png"), (JPEG, "image/jpeg"), (WEBP, "image/webp")],
)
def test_mime_is_detected_by_signature(data: bytes, mime: str) -> None:
    assert detect_mime(data) == mime


@pytest.mark.parametrize("data", [b"GIF89a...", b"", b"<svg></svg>", b"RIFF\x00\x00\x00\x00WAVE"])
def test_unknown_format_is_value_error(data: bytes) -> None:
    with pytest.raises(ValueError, match="формат"):
        detect_mime(data)


async def test_extract_returns_structured_findings() -> None:
    answer = {
        "urls": ["https://bank-secure.test/login"],
        "sender": "+7 900 000-00-00",
        "summary": "SMS о блокировке карты",
        "injection_attempt": False,
    }
    model = ScriptedModel(reply(json.dumps(answer)))

    findings = await ImageIntake(model).extract([PNG, JPEG])

    assert findings == IntakeFindings(**answer)
    request = model.requests[0]
    assert request["tools"] is None
    assert request["purpose"] == "intake"
    parts = request["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "image_url"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")


async def test_unknown_image_format_fails_before_any_request() -> None:
    model = ScriptedModel(reply("{}"))

    with pytest.raises(ValueError, match="формат"):
        await ImageIntake(model).extract([b"not an image"])

    assert model.requests == []


async def test_only_http_urls_of_sane_length_are_kept_up_to_five() -> None:
    urls = [
        "javascript:alert(1)",
        "ftp://files.test/x",
        "http://ok1.test/",
        "https://ok2.test/" + "a" * 3000,
        *[f"https://ok{i}.test/" for i in range(3, 10)],
    ]
    model = ScriptedModel(reply(json.dumps({"urls": urls})))

    findings = await ImageIntake(model).extract([PNG])

    assert findings.urls[0] == "http://ok1.test/"
    assert len(findings.urls) == 5
    assert all(url.startswith(("http://", "https://")) for url in findings.urls)
    assert all(len(url) <= 2048 for url in findings.urls)


async def test_long_sender_and_summary_are_clipped_in_fenced_answer() -> None:
    answer = {"sender": "s" * 500, "summary": "t" * 900, "injection_attempt": True}
    model = ScriptedModel(reply(f"```json\n{json.dumps(answer)}\n```"))

    findings = await ImageIntake(model).extract([WEBP])

    assert len(findings.sender or "") == 100
    assert len(findings.summary) == 300
    assert findings.injection_attempt is True


async def test_urls_of_wrong_type_are_asked_again() -> None:
    model = ScriptedModel(reply('{"urls": "http://x.test"}'), reply('{"urls": ["http://x.test"]}'))

    findings = await ImageIntake(model).extract([PNG])

    assert findings.urls == ["http://x.test"]


async def test_garbage_twice_gives_empty_findings() -> None:
    model = ScriptedModel(reply("мусор"), reply("ещё мусор"))

    findings = await ImageIntake(model).extract([PNG])

    assert findings.urls == []
    assert findings.summary == READ_FAILED_SUMMARY
