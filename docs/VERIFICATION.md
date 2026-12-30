# Release verification — Phase 8

- Offline tests: 23 passed, 8 database integration tests skipped by default
  (31 discovered). Four new dashboard checks cover separate dataset totals,
  calibration counts, replay policy reconciliation, and static directory contents.
- JavaScript: `node --check web/dist/app.js` passed.
- Prior Phase 6 native PostgreSQL 16.2 integration: 27 tests passed (including eight
  opt-in integration tests), 878,369 migrated transactions, 189,977 replay records,
  30 historical replay score comparisons, and successful HTTP smoke endpoints.
  The prior verification detail is stored in reports/backend_verification.json.
- Phase 7 browser checks: dataset switching, model benchmark, validation/test
  selector, replay policy selection/reset, and explainability. Published site:
  https://manish-intelligent-fraud-detection.independentluck4.chatgpt.site
- GitHub workflow definitions are supplied but have not yet run in GitHub.
- Docker Compose runtime is not verified. No claims of production readiness,
  real-world cost savings, or independent prospective test performance are made.

Recheck after upload: run GitHub Actions Project checks, verify Pages deployment,
and open the resulting page. For local full-stack verification, follow BACKEND.md.
