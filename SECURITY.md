# Security and deployment

This is an unsigned preview release. Verify the SHA-256 checksum against a trusted copy before running. For organizational deployment, build from reviewed source, scan the exact runtime and sign with your organization's certificate. Keep the installation directory protected from modification and per-user data private.

Set ATLAS_RESTRICTED=1 in the launching environment to reject custom Python and require SafeTensors for attached weights in both the UI and worker. This is an application preference, not an OS sandbox. A user who controls the runtime can change it. Custom modules have the user's full permissions. Only approve trusted local code. Graphs, model files and trace recordings can consume large amounts of memory. Review provenance before loading. Do not share trace files, datasets, model paths, local logs or benchmarks without reviewing their contents.

Set ATLAS_HOME to a writable per-user directory for settings and SQLite benchmark history. Avoid shared or network-mounted databases. Back up this folder before upgrades. No remote service, usage reporting or automatic update check is required. Review the pinned dependencies and local deployment requirements before each release.

Report sensitive issues privately to the repository owner via GitHub private vulnerability reporting when available. Do not post private models, credentials or sensitive execution data in public issues.

MCP only grants file access through operator-provided aliases. Register files in access-controlled directories and avoid symlinks to mutable input locations. A client can request model execution, architecture source, hashes, loss, activation statistics and hardware information. Only connect trusted clients. Their own data handling and retention policies apply. The desktop and MCP CUDA worker may launch the executable specified by ATLAS_CUDA_PYTHON. Protect this setting and the target environment from untrusted changes.
