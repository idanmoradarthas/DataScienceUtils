"""Tests for Tier 2 deduplication judge pins and llm_pin_for.sh helper."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PINS_FILE = REPO_ROOT / ".github" / "tier2" / "pins.env"
PIN_HELPER = REPO_ROOT / ".github" / "tier2" / "llm_pin_for.sh"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY="VALUE" environment file."""
    pins = {}
    pattern = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"([^"]*)"\s*$')
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pattern.match(line)
            if m:
                pins[m.group(1)] = m.group(2)
    return pins


def test_pins_env_parses_and_llm_pins_are_valid():
    """Verify pins.env parses and LLM models and digests are non-empty, distinct, and valid sha256."""
    assert PINS_FILE.is_file(), f"pins.env missing at {PINS_FILE}"
    pins = parse_env_file(PINS_FILE)

    assert "OLLAMA_LLM_MODEL" in pins
    assert "OLLAMA_LLM_MANIFEST_DIGEST" in pins
    assert "OLLAMA_LLM_ALT_MODEL" in pins
    assert "OLLAMA_LLM_ALT_MANIFEST_DIGEST" in pins

    model = pins["OLLAMA_LLM_MODEL"]
    alt_model = pins["OLLAMA_LLM_ALT_MODEL"]
    digest = pins["OLLAMA_LLM_MANIFEST_DIGEST"]
    alt_digest = pins["OLLAMA_LLM_ALT_MANIFEST_DIGEST"]

    assert model, "OLLAMA_LLM_MODEL is empty"
    assert alt_model, "OLLAMA_LLM_ALT_MODEL is empty"
    assert model != alt_model, "OLLAMA_LLM_MODEL and OLLAMA_LLM_ALT_MODEL must be different"

    sha256_pattern = re.compile(r"^[0-9a-f]{64}$")
    assert sha256_pattern.match(digest), f"OLLAMA_LLM_MANIFEST_DIGEST '{digest}' is not a valid 64-char hex sha256"
    assert sha256_pattern.match(alt_digest), (
        f"OLLAMA_LLM_ALT_MANIFEST_DIGEST '{alt_digest}' is not a valid 64-char hex sha256"
    )


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="llm_pin_for.sh only runs on Linux CI runners; on Windows 'bash' is the WSL launcher stub",
)
class TestLlmPinForHelper:
    """Tests for .github/tier2/llm_pin_for.sh."""

    def run_helper(self, model: str, pins_file: Path | str | None = None) -> subprocess.CompletedProcess:
        """Run llm_pin_for.sh for a model, optionally against a custom pins file."""
        args = ["bash", str(PIN_HELPER), model]
        if pins_file is not None:
            args.append(str(pins_file))
        return subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

    def test_default_model_returns_default_digest(self):
        """The default model resolves to the default manifest digest."""
        pins = parse_env_file(PINS_FILE)
        proc = self.run_helper(pins["OLLAMA_LLM_MODEL"])
        assert proc.returncode == 0
        assert proc.stdout.strip() == pins["OLLAMA_LLM_MANIFEST_DIGEST"]
        assert proc.stderr == ""

    def test_alt_model_returns_alt_digest(self):
        """The alternate model resolves to the alternate manifest digest."""
        pins = parse_env_file(PINS_FILE)
        proc = self.run_helper(pins["OLLAMA_LLM_ALT_MODEL"])
        assert proc.returncode == 0
        assert proc.stdout.strip() == pins["OLLAMA_LLM_ALT_MANIFEST_DIGEST"]
        assert proc.stderr == ""

    def test_unpinned_model_returns_empty_and_exits_zero(self):
        """A model without a pin prints nothing and exits 0."""
        proc = self.run_helper("gemma4:e4b")
        assert proc.returncode == 0
        assert proc.stdout == ""

    def test_empty_digest_fails_closed(self, tmp_path):
        """A matching model with an empty digest exits 1 and prints nothing."""
        temp_pins = tmp_path / "pins.env"
        temp_pins.write_text(
            'OLLAMA_LLM_MODEL="granite4.1:3b"\n'
            'OLLAMA_LLM_MANIFEST_DIGEST=""\n'
            'OLLAMA_LLM_ALT_MODEL="phi4-mini:3.8b"\n'
            'OLLAMA_LLM_ALT_MANIFEST_DIGEST="b9db5daa27583d278796ac1fceaa934d09d09b3688a82e5889d089535b8c7a38"\n',
            encoding="utf-8",
        )
        proc = self.run_helper("granite4.1:3b", temp_pins)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert "unset or empty" in proc.stderr

        # Also test alt model with empty digest
        temp_pins_alt = tmp_path / "pins_alt.env"
        temp_pins_alt.write_text(
            'OLLAMA_LLM_MODEL="granite4.1:3b"\n'
            'OLLAMA_LLM_MANIFEST_DIGEST="59b95aeac3cf33b93391c475aa78a53230cdfb06ea1063485e4d28d6c48ae2a8"\n'
            'OLLAMA_LLM_ALT_MODEL="phi4-mini:3.8b"\n'
            'OLLAMA_LLM_ALT_MANIFEST_DIGEST=""\n',
            encoding="utf-8",
        )
        proc_alt = self.run_helper("phi4-mini:3.8b", temp_pins_alt)
        assert proc_alt.returncode == 1
        assert proc_alt.stdout == ""
        assert "unset or empty" in proc_alt.stderr

    def test_missing_pins_file_exits_one(self, tmp_path):
        """A missing pins file exits 1 with a clear message."""
        non_existent = tmp_path / "does_not_exist.env"
        proc = self.run_helper("granite4.1:3b", non_existent)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert "pins file not found" in proc.stderr


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="verify_llm_manifest.sh only runs on Linux CI runners; on Windows 'bash' is the WSL launcher stub",
)
class TestVerifyLlmManifest:
    """Tests for .github/tier2/verify_llm_manifest.sh: where it looks for the manifest of each kind of model name."""

    SCRIPT = REPO_ROOT / ".github" / "tier2" / "verify_llm_manifest.sh"

    @staticmethod
    def _store(tmp_path: Path, relative: str) -> str:
        """Write a manifest below ``tmp_path/manifests/<relative>`` and return its sha256."""
        manifest = tmp_path / "manifests" / relative
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{"layers": [], "config": {"digest": "sha256:abc"}}', encoding="utf-8")
        return hashlib.sha256(manifest.read_bytes()).hexdigest()

    def _run(self, tmp_path: Path, model: str, *pin: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.SCRIPT), model, *pin],
            env={**os.environ, "OLLAMA_MODELS": str(tmp_path)},
            capture_output=True,
            text=True,
            check=False,
        )

    @pytest.mark.parametrize(
        ("model", "stored"),
        [
            ("granite4.1:3b", "registry.ollama.ai/library/granite4.1/3b"),
            ("granite4.1", "registry.ollama.ai/library/granite4.1/latest"),
            ("batiai/gemma4-26b:q3", "registry.ollama.ai/batiai/gemma4-26b/q3"),
            ("hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-IQ3_XXS", "hf.co/unsloth/gemma-4-26B-A4B-it-GGUF/UD-IQ3_XXS"),
            ("registry.ollama.ai/library/phi4-mini:3.8b", "registry.ollama.ai/library/phi4-mini/3.8b"),
            ("registry/team/model:tag", "registry/team/model/tag"),
            ("localhost:5000/team/model:tag", "localhost:5000/team/model/tag"),
            ("localhost:5000/team/model", "localhost:5000/team/model/latest"),
        ],
        ids=[
            "library",
            "library latest",
            "user model",
            "other host",
            "explicit registry",
            "host without a dot",
            "host with a port",
            "host with a port, no tag",
        ],
    )
    def test_the_manifest_of_every_kind_of_name_is_found_and_verified(self, tmp_path: Path, model: str, stored: str):
        """Library, user, other-host and explicit-host names each map to the folder ``ollama pull`` writes."""
        digest = self._store(tmp_path, stored)
        found = self._run(tmp_path, model)
        assert found.returncode == 0, found.stderr
        assert f"Local manifest sha256: {digest}" in found.stdout
        assert self._run(tmp_path, model, digest).returncode == 0
        wrong = self._run(tmp_path, model, "0" * 64)
        assert wrong.returncode == 1
        assert "digest mismatch" in wrong.stderr

    def test_a_manifest_kept_in_lower_case_is_found_for_a_mixed_case_name(self, tmp_path: Path):
        """The quant tag of a Hugging Face model may be written in capitals while Ollama stores it in lower case."""
        digest = self._store(tmp_path, "hf.co/unsloth/gemma-4-26b-a4b-it-gguf/ud-iq3_xxs")
        found = self._run(tmp_path, "hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-IQ3_XXS")
        assert found.returncode == 0, found.stderr
        assert f"Local manifest sha256: {digest}" in found.stdout

    def test_a_manifest_kept_in_capitals_is_found_for_a_lower_case_name(self, tmp_path: Path):
        """The case does not matter in either direction."""
        digest = self._store(tmp_path, "hf.co/unsloth/Gemma-GGUF/UD-IQ3_XXS")
        found = self._run(tmp_path, "hf.co/unsloth/gemma-gguf:ud-iq3_xxs", digest)
        assert found.returncode == 0, found.stderr
        assert f"Local manifest sha256: {digest}" in found.stdout

    @pytest.mark.parametrize("folder", ["models[1]", "models*", "mo?els", "models [a-z]"])
    def test_pattern_characters_in_the_models_folder_are_taken_literally(self, tmp_path: Path, folder: str):
        """``[1]`` or ``*`` in OLLAMA_MODELS must not be read as a find pattern, in either lookup."""
        store = tmp_path / folder
        digest = self._store(store, "hf.co/unsloth/gemma-4-26b-a4b-it-gguf/ud-iq3_xxs")
        found = self._run(store, "hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-IQ3_XXS", digest)
        assert found.returncode == 0, found.stderr
        assert f"Local manifest sha256: {digest}" in found.stdout
        exact = self._run(store, "hf.co/unsloth/gemma-4-26b-a4b-it-gguf:ud-iq3_xxs", digest)
        assert exact.returncode == 0, exact.stderr

    def test_a_missing_manifest_names_the_place_it_looked_in(self, tmp_path: Path):
        """No manifest: exit 1 and the error says which path was expected (a user model is not looked up in library)."""
        self._store(tmp_path, "registry.ollama.ai/library/gemma4-26b/q3")
        missing = self._run(tmp_path, "batiai/gemma4-26b:q3")
        assert missing.returncode == 1
        assert "registry.ollama.ai/batiai/gemma4-26b/q3" in missing.stderr
