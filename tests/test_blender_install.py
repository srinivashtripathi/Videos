import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("bash"), "Bash is required to exercise the Linux installer.")
class BlenderInstallTests(unittest.TestCase):
    def run_installer(self, download_condition, checksum_condition="true"):
        script = (
            Path(__file__).resolve().parents[1]
            / ".github" / "scripts" / "install_blender.sh"
        ).read_text(encoding="utf-8")
        mocks = f"""
last_source=""
curl() {{
  last_source="$*"
  echo "FETCH $last_source"
  if {download_condition}; then return 0; else return 22; fi
}}
sha256sum() {{
  cat >/dev/null
  {checksum_condition}
}}
mkdir() {{ :; }}
tar() {{ echo "EXTRACT_VERIFIED_ARCHIVE"; }}
"""
        return subprocess.run(
            [shutil.which("bash"), "--noprofile", "--norc"],
            input=(mocks + script).encode("utf-8"),
            capture_output=True,
            timeout=30,
            check=False,
        )

    def test_http_failure_uses_the_next_mirror(self):
        result = self.run_installer('[[ "$last_source" == *mirrors.dotsrc.org* ]]')
        output = result.stdout.decode()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn("download failed", output)
        self.assertIn("mirrors.dotsrc.org", output)
        self.assertIn("EXTRACT_VERIFIED_ARCHIVE", output)
        self.assertNotIn("mirrors.ocf.berkeley.edu", output)

    def test_bad_checksum_tries_another_source_before_extracting(self):
        result = self.run_installer(
            "true", '[[ "$last_source" == *mirrors.dotsrc.org* ]]'
        )
        output = result.stdout.decode()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn("checksum mismatch", output)
        self.assertEqual(output.count("EXTRACT_VERIFIED_ARCHIVE"), 1)

    def test_no_verified_archive_fails_without_extraction(self):
        result = self.run_installer("true", "false")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No Blender source", result.stdout.decode())
        self.assertNotIn("EXTRACT_VERIFIED_ARCHIVE", result.stdout.decode())


if __name__ == "__main__":
    unittest.main()
