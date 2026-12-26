"""Exercise the Read the Docs publication checks without network access."""

import json
from unittest.mock import patch

import publish_docs as docs
import pytest

CONFIG = '{"identifier":"main","active":true}'
PAGE = "<title>AutoHybTS 1.0.0rc7</title>"


def builds(sha, state="finished", success=True, number=2):
    build = dict(
        version="latest",
        commit=sha,
        state={"code": state},
        success=success,
        id=number,
        urls={"build": "https://example.org/build"},
    )
    return json.dumps({"results": [build]})


@patch.object(docs.time, "sleep", return_value=None)
class TestPublishDocs:
    def check(self, responses, token="1:placeholder"):
        with (
            patch.object(docs, "get", side_effect=responses),
            patch.object(docs, "trigger") as trigger,
        ):
            docs.publish("pt-br", "current", "1.0.0rc7", token)
            return trigger

    def test_native_build_and_cached_page(self, sleep_mock):
        pending = builds("current", "building", None)
        self.check(
            [
                CONFIG,
                pending,
                pending,
                pending,
                builds("current"),
                "<title>AutoHybTS 1.0.0rc6</title>",
                builds("current"),
                PAGE,
            ],
            None,
        ).assert_not_called()

    def test_stale_build_triggers_once(self, sleep_mock):
        calls = self.check([CONFIG] + [builds("old")] * 4 + [builds("current"), PAGE])
        calls.assert_called_once_with("autohybts", "1:placeholder")

    def test_late_native_build_without_secret(self, sleep_mock):
        responses = [CONFIG] + [builds("old")] * 15 + [builds("current"), PAGE]
        self.check(responses, None).assert_not_called()
        assert sleep_mock.call_count == 15

    def test_cancelled_build_followed_by_success(self, sleep_mock):
        responses = [CONFIG] + [builds("current", "cancelled", False)] * 4
        self.check([*responses, builds("current", number=3), PAGE], None).assert_not_called()

    def test_missing_secret(self, sleep_mock):
        with pytest.raises(SystemExit, match="RTD_PT_HOOK"):
            self.check([CONFIG] + [builds("old")] * 60, None)
        assert sleep_mock.call_count == 59

    def test_wrong_branch(self, sleep_mock):
        with pytest.raises(SystemExit, match="Activate latest"):
            self.check([CONFIG.replace("main", "master")])

    def test_failed_rebuild(self, sleep_mock):
        with pytest.raises(SystemExit, match="Build failed"):
            self.check(
                [CONFIG] + [builds("old", number=1)] * 3 + [builds("current", success=False)]
            )

    def test_hook_scope(self, sleep_mock):
        with patch.object(docs.subprocess, "check_output", return_value="403") as request:
            with pytest.raises(SystemExit, match="HTTP 403"):
                docs.trigger("autohybts-english", "99:placeholder")
            args, kwargs = request.call_args
            assert "placeholder" not in str(args)
            assert "branches=main" in kwargs["input"]
            assert args[0][-1].endswith("/autohybts-english/99/")
