# Publishing checklist

## 1. GitHub (repository `blackorange-mega/cstarnet`)

1. On github.com, create an **empty** public repository named `cstarnet` under
   `blackorange-mega` (no README, no license, no .gitignore: the project has them).
2. In a terminal, next to `cstarnet.bundle`:

   ```bash
   git clone cstarnet.bundle cstarnet-git
   cd cstarnet-git
   git remote set-url origin https://github.com/blackorange-mega/cstarnet.git
   git push -u origin main
   ```

   Git asks you to sign in to GitHub in the browser the first time.
3. On the repository page: Settings → Actions → allow workflows; the `tests` badge in the
   README turns green after the first run.
4. Add topics: `pytorch`, `c-star-algebra`, `operator-algebra`, `neural-networks`.

## 2. Zenodo DOI

On zenodo.org → GitHub, switch on `blackorange-mega/cstarnet`; every GitHub release then gets
a DOI. Make release `v0.1.0` on GitHub; put the DOI in CITATION.cff and the README.

## 3. PyPI

```bash
pip install build twine
python -m build
twine upload dist/*          # needs a PyPI account and an API token (typed by you, never shared)
```

## 4. Papers

- Paper drafts are kept outside this repository. A software paper for JOSS must be added as
  `paper/paper.md` and `paper/paper.bib` before submission (`paper/` is in .gitignore, so add them with `git add -f`). JOSS asks for a public repository with an OSI
  license, tests, documentation and a history of development; submit at joss.theoj.org.
