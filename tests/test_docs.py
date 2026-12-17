"""The documentation's links and tables of contents resolve, checked by `spiritlevel`.

Its settings are in `[tool.spiritlevel.links]` in `pyproject.toml`; the documents are the ones git tracks.
"""

import pathlib

import pytest
from spiritlevel.links import NotInGitWorkTree, check_project

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_docs_links_and_tables_of_contents_resolve():
    try:
        results, n_checked = check_project(ROOT)
    except NotInGitWorkTree:
        pytest.skip("the documents to check are the ones git tracks")
    assert n_checked > 0, "no tracked Markdown found, so this test checked nothing"
    assert results == {}, results
