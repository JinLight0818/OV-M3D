# OV-M3D iPhone agent rules
- Pure logic goes in Swift package `OVM3DCore` (no Apple-only imports). Test: `swift test`.
- Apple-framework code (ARKit, Vision, CoreML, SwiftUI) cannot be built on Linux: mark uncertain APIs `// VERIFY-ON-MAC` and list them in MANUAL_CHECKS.md.
- Never block the main thread with inference, depth processing or file writes.
- Offline only. No network, telemetry or analytics.
- UI strings Mongolian; identifiers and tests English.
- Never `git reset --hard`, amend, push, or revert changes you did not make.
- Multi-step work follows `.agent/PLANS.md`. Done = tests green + PLANS.md updated.
- Never claim hardware paths (iPhone, USB, iGPU) work without a recorded manual check; mark them UNVERIFIED.
- Never run sudo or change system config from scripts; print the commands instead.
