# A5 tree acceptance checklist

Record candidate and baseline SHAs, loaded module paths, torch_npu, CANN, Triton,
physical device and visible ordinal, head count, gears and flags. Verify reservation,
lease and idle card before using NPU 5. Use a separate worker per arm.

- [ ] Force all three flags off and compare with the original checkout. Unset must
  preserve baseline. Enable one flag at a time, prove dispatch, then test combinations.
  Check defaults and registration in envs.py. Reject an apparent win on a fallback.
- [ ] Capture once per gear. Retain QSL, cache, table, descriptors and workspaces until
  the last consumer. Compare pointers and strides across replays. Mutate prefixes,
  parents, counts, winners, table contents and active masks in place. Inspect traces
  for D2H, item(), allocations outside graph pools, recapture and stale stream reads.
- [ ] Horse A — test odd/even C2, C1, 0/511/512/513 compressed lengths and page
  crossings. Check low nibble first, scale per 32, signed weights after ReLU,
  invalid high scores, ties at cutoff, unique members and contiguous -1 padding.
  Separate short chronological indices from joint selection. Compare K, scale,
  folded groups of eight and untouched bytes, including page zero and inactive rows.
- [ ] Require Ascend950PR compiler UB report for worst head/depth tile. Sum aligned
  live vector buffers, masks, reductions, double buffering and temporaries against
  usable per-core UB from the actual SKU. Check spills, tail masks and launch bounds.
- [ ] Horse B — force same-width tables with different pointers, offsets or strides,
  aliased backing slabs with different page assignments, C1/C2 and SWA. Verify
  scratch lane disjointness, fixed W column, cache lifetime per plan, producer
  stream dependencies and last reader before workspace reuse.
- [ ] Arch — trace DP4/EP4 collective order and counts on every rank. Exercise
  precapture hits, one-rank misses, mixed prefill, empty rank and full → small →
  smaller → full. Require consistent fallback, no lazy per-rank capture. Poison
  GraphMetadata tails, topology, endpoint and acceptance. Check zeroed counts,
  false active, -1 paths and unchanged history. Recycle borrowed inputs immediately
  after staging. Verify one post commit per target and correct query compaction.
- [ ] Reject any eager/replay mismatch. Record 192 shapes and 384 replays per arm.
  For timing use warmed AB/BA, median paired ratio minus ratio MAD > 1.015.
  Inspect both orders and raw samples. The primary metrics cover merge, two-layer
  metadata reuse or layout snapshots only. Check other operators for regressions.
  9579 rooflines are estimates. Require separate uninstrumented 958d L15/L28
  runs with identical workloads, accepted lengths, tokens, FULL hit counts,
  throughput, step latency and peak memory. Keep synchronized profiles separate.
