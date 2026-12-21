# Contributing

1. Fork, then create a branch from `main`.
2. Install in editable mode with the test extras: `pip install -e ".[examples,test]"`.
3. Add a test for every change in behaviour; run `pytest tests`.
4. Keep the mapping to the papers explicit: cite the equation or section that a
   function implements in its docstring.
5. Record design decisions and experiment results in `WORKLOG.md` (date, what, why, result, files).
6. Open a pull request describing the change and the tests that cover it.
