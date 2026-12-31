# Standalone executables

Download the package for your system from **Assets** on a published release.
The app runs without a separate Python installation or build step.
[GitHub Releases](https://github.com/OlaKenji/pysrfit/releases)

| Platform | How to launch |
|---|---|
| macOS 26, Apple Silicon | Open the DMG and drag PySRFit to Applications. |
| Windows x64 | Extract the ZIP and open `PySRFit.exe` inside the extracted folder. |
| Linux x86-64 | Extract the archive and run `./PySRFit/PySRFit`. Builds target Ubuntu 22.04 or compatible systems. |

Builds bundle Python, PyQt5, the fitting engine, and the MUD and legacy NeXus
readers. The macOS build has an ad hoc signature and the Windows build is unsigned.

## For maintainers

Run **Standalone executables** from the repository’s **Actions** tab to build
and download test artifacts. Select a platform to test its build on its own.
Pushing a new `v` tag that matches the version in
`pyproject.toml` builds all three packages and puts them on a
draft release for review before publication.
