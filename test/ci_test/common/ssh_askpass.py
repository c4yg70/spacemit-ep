#!/usr/bin/env python3
# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

"""Supply the configured SSH password without putting credentials in argv."""

import os
import sys


def main():
    variable = os.environ.get("SPACEMIT_CI_SSH_PASSWORD_ENV", "SPACEMIT_CI_SSH_PASSWORD")
    password = os.environ.get(variable)
    if not password:
        return 1
    sys.stdout.write(password + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
