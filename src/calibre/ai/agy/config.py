#!/usr/bin/env python
# License: GPLv3 Copyright: 2026, Kovid Goyal <kovid at kovidgoyal.net>

import os
import shutil
from functools import partial

from qt.core import QComboBox, QFormLayout, QLabel, QLineEdit, QSpinBox, QWidget

from calibre.ai.agy import AgyAI
from calibre.ai.agy.backend import BUILTIN_MODELS, resolve_command
from calibre.ai.prefs import pref_for_provider, set_prefs_for_provider
from calibre.ai.utils import configure
from calibre.gui2 import error_dialog
from calibre.utils.localization import _

pref = partial(pref_for_provider, AgyAI.name)


class ConfigWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        l = QFormLayout(self)
        l.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        la = QLabel(
            '<p>'
            + _(
                'Use the local Antigravity CLI (<code>agy -p</code>) as the AI provider inside calibre. '
                'Book metadata and your prompt are passed directly to <code>agy</code> and streamed back into calibre.'
            )
        )
        la.setWordWrap(True)
        l.addRow(la)

        self.command_edit = ce = QLineEdit(self)
        ce.setClearButtonEnabled(True)
        ce.setPlaceholderText(_('Path to agy executable, defaults to {}').format(AgyAI.DEFAULT_COMMAND))
        ce.setToolTip(_('Enter the path to the agy CLI executable, or leave blank to use {}').format(AgyAI.DEFAULT_COMMAND))
        ce.setText(pref('command') or '')
        l.addRow(_('&agy executable:'), ce)

        self.model_combo = mc = QComboBox(self)
        mc.setEditable(True)
        for model_id, label in BUILTIN_MODELS:
            display = f'{label} [{model_id}]' if model_id else label
            mc.addItem(display, model_id)
        saved_model = (pref('text_model') or '').strip()
        idx = mc.findData(saved_model)
        if idx >= 0:
            mc.setCurrentIndex(idx)
        else:
            mc.setEditText(saved_model)
        mc.setToolTip(_('Select a model for agy (--model), or leave on Default to use your configured agy default model.'))
        l.addRow(_('&Model:'), mc)

        self.effort_combo = ec = QComboBox(self)
        for effort_val, effort_label in (
            ('auto', _('Auto (default)')),
            ('low', _('Low')),
            ('medium', _('Medium')),
            ('high', _('High')),
            ('xhigh', _('Extra High')),
            ('max', _('Max')),
        ):
            ec.addItem(effort_label, effort_val)
        saved_effort = pref('effort') or 'auto'
        eidx = ec.findData(saved_effort)
        ec.setCurrentIndex(max(0, eidx))
        ec.setToolTip(_('Reasoning effort passed to agy (--effort).'))
        l.addRow(_('Reasoning &effort:'), ec)

        self.timeout_sb = t = QSpinBox(self)
        t.setRange(15, 600), t.setSingleStep(5), t.setSuffix(_(' seconds'))
        t.setValue(int(pref('timeout', 120) or 120))
        l.addRow(_('&Timeout:'), t)

    @property
    def command(self) -> str:
        return self.command_edit.text().strip()

    @property
    def text_model(self) -> str:
        idx = self.model_combo.currentIndex()
        if idx >= 0:
            data = self.model_combo.itemData(idx)
            display = self.model_combo.itemText(idx)
            if self.model_combo.currentText() == display and data is not None:
                return str(data)
        raw = self.model_combo.currentText().strip()
        if raw.endswith(']') and '[' in raw:
            return raw.rpartition('[')[-1][:-1].strip()
        return raw

    @property
    def effort(self) -> str:
        return str(self.effort_combo.currentData() or 'auto')

    @property
    def timeout(self) -> int:
        return self.timeout_sb.value()

    @property
    def settings(self) -> dict[str, str | int]:
        ans: dict[str, str | int] = {
            'text_model': self.text_model,
            'effort': self.effort,
            'timeout': self.timeout,
        }
        if cmd := self.command:
            ans['command'] = cmd
        return ans

    @property
    def is_ready_for_use(self) -> bool:
        exe = resolve_command(self.command)
        return bool((os.path.isfile(exe) and os.access(exe, os.X_OK)) or shutil.which(exe))

    def validate(self) -> bool:
        exe = resolve_command(self.command)
        if not ((os.path.isfile(exe) and os.access(exe, os.X_OK)) or shutil.which(exe)):
            error_dialog(
                self,
                _('agy executable not found'),
                _('Could not find an executable agy CLI at: {}').format(exe),
                show=True,
            )
            return False
        return True

    def save_settings(self) -> None:
        set_prefs_for_provider(AgyAI.name, self.settings)


if __name__ == '__main__':
    configure(AgyAI.name)
