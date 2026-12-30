# Contributing

Contributions are welcome, and they are greatly appreciated! Every little bit helps, and credit will always be given.

## Types of Contributions

### Report Bugs

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help wanted" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with "enhancement" and "help wanted" is open to whoever wants to implement it.

### Write Documentation

You can never have enough documentation! Please feel free to contribute to any part of the documentation, such as the official docs, docstrings, or even on the web in blog posts, articles, and such.

### Submit Feedback

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions are welcome :)

## Get Started!

Ready to contribute? Here's how to set up `ravest` for local development.

1. Download a copy of `ravest` locally.
2. Install `ravest` using `poetry`:

    ```console
    $ poetry install
    $ poetry run pre-commit install
    ```

3. Use `git` (or similar) to create a branch for local development and make your changes:

    ```console
    $ git checkout -b name-of-your-bugfix-or-feature
    ```

4. Make sure the pre-commit hooks and the tests pass:

    ```console
    $ poetry run pre-commit run --all-files
    $ poetry run pytest
    ```

5. Commit your changes and open a pull request.

## Code style

Ravest uses ruff for linting and formatting, run through pre-commit; its rules are in `pyproject.toml`.

* Lines are at most 120 characters, in code, comments and docstrings alike. Docstrings follow the numpydoc style.
* At each commit, ruff checks the staged files, applies its safe fixes and formats the code. If anything changes, the commit stops: check the changes with `git diff`, stage them, and commit again.
* The tests and example notebooks are checked but not formatted, so please lay them out by hand to read well.
* Unsafe fixes are reported but not applied. To apply them to a file, run `poetry run pre-commit run ruff-unsafe-fix --hook-stage manual --files <path>` and review the result.
* To run every hook on every file: `poetry run pre-commit run --all-files`.

## Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include additional tests if appropriate.
2. If the pull request adds functionality, the docs should be updated.
3. The pull request should work for all currently supported operating systems and versions of Python.

## Code of Conduct

Please note that the `ravest` project is released with a Code of Conduct. By contributing to this project you agree to abide by its terms.
