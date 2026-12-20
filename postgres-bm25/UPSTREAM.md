# psql_bm25s upstream

- Source: https://github.com/Intelligent-Internet/psql_bm25s (Apache-2.0, `psql_bm25s/LICENSE`)
- Snapshot: commit `d1c1db7` ("Release 0.4.14"), extension version 0.4.14, taken with
  `git archive` on 2026-12-20 from the working copy that built the production image.
  That working copy had no local modifications (clean tree, on upstream main).
- Why it is vendored: the build must not depend on upstream staying online. Before updating,
  diff the new upstream against this snapshot and read the release notes: the lock behaviour
  described in README.md matters to Archon.
