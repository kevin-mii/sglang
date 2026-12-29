# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for a named provider using the shared megakernel contract."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.kernel_plugins.megakernel import lifecycle as binding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestModelForward(CustomTestCase):
    def test_named_rocm_binding(self):
        cfg = SimpleNamespace(model_forward_backend=None, enable_megakernel=False)
        args = object()
        with (
            patch.object(binding, "resolving_view", return_value=cfg),
            patch("sglang.srt.platforms.current_platform") as platform,
        ):
            self.assertIsNone(binding._provider_binding(args))
            platform.get_megakernel_binding.assert_not_called()
            cfg.model_forward_backend = "mono"
            platform.is_rocm.return_value = False
            with self.assertRaisesRegex(ValueError, "requires ROCm"):
                binding._provider_binding(args)
            platform.is_rocm.return_value = True
            self.assertIs(
                binding._provider_binding(args),
                platform.get_megakernel_binding.return_value,
            )
            platform.get_megakernel_binding.assert_called_once_with(args)
            cfg.enable_megakernel = True
            with self.assertRaisesRegex(ValueError, "without --enable-megakernel"):
                binding._provider_binding(args)


if __name__ == "__main__":
    unittest.main()
