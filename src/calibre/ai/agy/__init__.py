#!/usr/bin/env python
# License: GPLv3 Copyright: 2026, Kovid Goyal <kovid at kovidgoyal.net>

from importlib import import_module
from typing import TYPE_CHECKING

from calibre.customize import AIProviderPlugin
from calibre.utils.localization import _

if TYPE_CHECKING:
    from types import ModuleType

    from calibre.ai import AICapabilities
else:
    AICapabilities = object


class AgyAI(AIProviderPlugin):
    DEFAULT_COMMAND = '/Users/admin/.local/bin/agy'
    name = 'AgyAI'
    version = (1, 0, 0)
    description = _('AI services using the local Antigravity CLI (agy -p), passing book metadata and prompts to agy.')
    author = 'Custom'
    builtin_live_module_name = 'calibre.ai.agy.backend'

    @property
    def capabilities(self) -> AICapabilities:
        from calibre.ai import AICapabilities

        return AICapabilities.text_to_text

    @property
    def builtin_live_module(self) -> ModuleType | None:
        if (ans := getattr(self, '_builtin_live_module', None)) is None:
            ans = self._builtin_live_module = import_module(self.builtin_live_module_name)
        return ans
