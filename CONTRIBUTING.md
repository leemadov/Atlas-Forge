# Contributing to Atlas Forge

Follow the [source installation instructions](README.md#install-from-source) with Python 3.12. Create a topic branch and keep changes focused. Run the tests from the repository root in your activated environment.

```sh
python -m unittest -v
```

Include a small reproducible example and regression test for bug fixes. For interface changes include a screenshot with synthetic data. For performance claims report the device, precision, dataset, batch, sequence length, warmup and timing method. Identify skipped tests and distinguish measured values from estimates.

Keep credentials, local settings, private data, model weights and benchmark databases out of commits and issue reports. See [SECURITY.md](SECURITY.md) before sharing diagnostics.

Contributions to the source code use the [MIT license](LICENSE). Preserve third-party attribution and review [NOTICE.md](NOTICE.md) for branding and redistribution terms.
