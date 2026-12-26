# SPDX-License-Identifier: AGPL-3.0-only


def pytest_configure(config):
    config.addinivalue_line("markers", "server: heavyweight tests requiring studio venv")
    config.addinivalue_line("markers", "e2e: end-to-end tests requiring network and venv creation")
    config.addinivalue_line("markers", "slow: tests needing a GPU and a model download")
