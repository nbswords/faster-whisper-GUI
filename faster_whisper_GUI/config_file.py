# coding:utf-8
"""Where the GUI reads and saves its settings.

The repo ships machine-neutral defaults; each user's own settings (paths,
tokens) are saved to a separate, git-ignored file so they never end up in a
commit or overwrite the defaults.
"""

import os

USER_CONFIG_FILE = os.path.abspath("./fasterWhisperGUIConfig.json")
DEFAULT_CONFIG_FILE = os.path.abspath("./fasterWhisperGUIConfig.default.json")


def config_file_to_read() -> str:
    return USER_CONFIG_FILE if os.path.isfile(USER_CONFIG_FILE) else DEFAULT_CONFIG_FILE
