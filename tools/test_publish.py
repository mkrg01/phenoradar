"""Exercise the publication gate locally without credentials or GitHub calls."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish


class PublicationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sha = "a" * 40
        self.tag = "v0.11.0"
        self.draft = dict(tag_name=self.tag, target_commitish=self.sha, draft=True, assets=[])
        for platform in ("linux-x86_64", "macos-universal"):
            self.archive = self.root / f"phenoradar-{self.tag}-{platform}.tar.gz"
            self.archive.write_bytes(platform.encode())
            Path(f"{self.archive}.sha256").write_text(
                f"{publish.checksum(self.archive)}  {self.archive.name}\n")

    def run_publish(self):
        publish.publish("example/phenoradar", "42", self.tag, self.sha, self.root)

    @patch("publish.request")
    def test_resume_draft_and_verify_before_publication(self, request):
        files = publish.collect(self.root, self.tag)
        ready = [dict(name=p.name, digest="sha256:" + publish.checksum(p)) for p in files]
        self.draft["assets"] = ready[:1]
        request.side_effect = [
            self.draft, ready[1], ready[2], dict(self.draft, assets=ready),
            dict(draft=False, html_url="mock release"),
        ]
        self.run_publish()
        calls = request.call_args_list
        self.assertEqual(len(calls), 5)
        for call, path in zip(calls[1:3], files[1:]):
            self.assertTrue(call.args[0].endswith("/42/assets?name=" + path.name))
            self.assertEqual(hashlib.sha256(call.args[1]).hexdigest(), publish.checksum(path))
        self.assertEqual(calls[-1].kwargs["method"], "PATCH")
        self.assertEqual(json.loads(calls[-1].args[1]), {"draft": False})

    @patch("publish.request")
    def test_invalid_local_assets_never_reach_github(self, request):
        self.archive.write_bytes(b"changed")
        with self.assertRaisesRegex(SystemExit, "Checksum mismatch"):
            self.run_publish()
        self.archive.unlink()
        with self.assertRaisesRegex(SystemExit, "Missing"):
            self.run_publish()
        request.assert_not_called()

    @patch("publish.request")
    def test_wrong_draft_or_assets_stop_before_upload(self, request):
        for change in (dict(draft=False), dict(tag_name="v0.10.0"),
                       dict(target_commitish="b" * 40),
                       dict(assets=[dict(name=self.archive.name, digest="wrong")])):
            request.reset_mock()
            request.return_value = dict(self.draft, **change)
            with self.assertRaises(SystemExit):
                self.run_publish()
            request.assert_called_once()

    @patch("publish.request")
    def test_bad_remote_digest_prevents_publication(self, request):
        request.side_effect = [self.draft, dict(digest="wrong")]
        with self.assertRaisesRegex(SystemExit, "Upload mismatch"):
            self.run_publish()
        self.assertEqual(request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
