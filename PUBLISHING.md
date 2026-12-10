# Building and publishing docmt-eval

## Before the first release

1. Add `authors` (and optionally `[project.urls]`) in `pyproject.toml`.
2. Check that the name is still free: https://pypi.org/project/docmt-eval/
   should return "Not Found".
3. Bump `version` in `pyproject.toml` for every release (PyPI never accepts
   the same version twice).

## Build and check

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
rm -rf dist && python -m build      # creates dist/*.tar.gz and dist/*.whl
twine check dist/*
```

## Try it on TestPyPI first

Create an account and an API token at https://test.pypi.org/manage/account/token/,
then:

```bash
twine upload --repository testpypi dist/*
# user: __token__   password: the pypi-... token
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ docmt-eval
docmt-eval --version
```

## Publish to PyPI

Create a token at https://pypi.org/manage/account/token/ (scope it to the
project after the first upload), then:

```bash
twine upload dist/*
```

To avoid typing the token, put it in `~/.pypirc`:

```ini
[pypi]
username = __token__
password = pypi-...
```

## Optional: publish from GitHub Actions (trusted publishing)

Once the code is on GitHub, register the repository as a trusted publisher on
PyPI (project settings > Publishing) and add `.github/workflows/publish.yml`:

```yaml
name: publish
on:
  release:
    types: [published]
jobs:
  pypi:
    runs-on: ubuntu-latest
    environment: pypi
    permissions:
      id-token: write
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install build && python -m build
      - uses: pypa/gh-action-pypi-publish@release/v1
```

Then every GitHub release uploads the new version without any token.
