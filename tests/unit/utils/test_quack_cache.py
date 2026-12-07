"""CPU-only check of the installed Quack cache API; no model or kernel execution."""

import json
import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Pinned Quack/CUTLASS runtime is Linux-only")
def test_explicit_quack_cache_does_not_require_a_username(tmp_path):
    cache = tmp_path / "owned quack cache"
    env = {k: v for k, v in os.environ.items() if k not in ("LOGNAME", "USER", "LNAME", "USERNAME")}
    env["QUACK_CACHE_DIR"] = str(cache)
    code = textwrap.dedent(
        """
        import json, os, stat, sys
        from pathlib import Path
        from unittest.mock import patch

        # Import the real installed package only after setting its supported
        # environment variable. No backend/compile function is invoked.
        import quack.cache
        import quack.cache.jit as jit

        expected = Path(sys.argv[1])
        assert quack.cache.CACHE_DIR == str(expected)
        assert quack.cache.CACHE_ENABLED
        assert jit._state is quack.cache
        os.umask(0o077)
        with patch.object(jit, 'getuser', side_effect=KeyError('UID has no username')) as fallback:
            actual = jit.get_cache_path()
            fallback.assert_not_called()
        assert actual == expected == expected.resolve()
        assert actual.is_dir() and actual.stat().st_uid == os.getuid()
        # Owner-only permissions; a setgid bit inherited from a setgid parent such as /tmp is not access.
        assert stat.S_IMODE(actual.stat().st_mode) & 0o777 == 0o700
        (actual / 'writable').write_text('owned cache')
        print(json.dumps({'cache': str(actual), 'fallback_calls': fallback.call_count}))
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(cache)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"cache": str(cache), "fallback_calls": 0}
