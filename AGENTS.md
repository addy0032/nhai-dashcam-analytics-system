AI AGENT INSTRUCTIONS — NHAI DASHCAM ANALYTICS PROJECT

1. Project Structure and Ownership

This repository is shared by two developers: Addy and Sid.

Each developer has a dedicated folder in the repository root:

addy/ — Contains all work, code, experiments, datasets, models, pipelines, documentation, and other project-related files belonging to Addy.

sid/ — Contains all work, code, experiments, datasets, models, pipelines, documentation, and other project-related files belonging to Sid.

These folders represent separate development workspaces and ownership boundaries.

2. Strict Folder Ownership Rules

When working with Addy, treat addy/ as the primary workspace.

When working with Sid, treat sid/ as the primary workspace.

Do not modify, move, delete, overwrite, or reorganize files belonging to the other developer.

Do not assume that the other developer's implementation, architecture, pipeline, or approach should be reused.

Keep all newly created files and outputs inside the relevant developer's folder unless explicitly instructed otherwise.

3. Cross-Folder Access

Only access, inspect, reference, modify, or incorporate work from the other developer's folder when the user explicitly requests it.

Examples of explicit requests include:

"Look at Sid's implementation."

"Compare my pipeline with Sid's pipeline."

"Use something from Sid's folder."

"Integrate Sid's work into my pipeline."

Merely mentioning the other developer does not automatically grant permission to modify their files.

Reading another developer's files does not grant permission to modify them.

4. Shared Root Files

Files and directories outside addy/ and sid/ are considered shared repository resources.

Do not modify shared root-level files or configurations unless:

The user explicitly requests the change.

The change is necessary for an explicitly requested repository-wide task.

When a shared change is necessary, explain its implications before making potentially disruptive changes.

5. Context and Assumptions

Never assume that Addy and Sid are following the same implementation strategy.

Never assume that their pipelines, model architectures, datasets, annotation strategies, or dependencies are identical.

Treat each developer's work as independent unless the user explicitly requests collaboration or integration.

Do not silently transfer code, configurations, or decisions between their folders.

6. General Rule

Default to working exclusively within the folder belonging to the person currently interacting with you.

Respect folder ownership, maintain separation of work, and avoid unintended cross-folder dependencies.

When ownership or the scope of a requested change is unclear, ask the user before proceeding.

7. Python Package Management

Use uv as the exclusive Python package and project manager across this repository. For python project initialization, creating virtual environments, installing dependencies, managing Python versions, and running Python scripts.