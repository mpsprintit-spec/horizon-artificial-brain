# Horizon trained continuation checkpoint

This directory contains **one** authenticated continuation Brain, not extra
thinking machinery. The raw lineage was selected because both raw and edge
passed the same causal/replay panels and the raw lineage is smaller. They
share ancestry; do not combine their neurons or journals.

- horizon-brain-89689.json.gz: complete schema-20 checkpoint including the
  learned network, V6 composition state, activation, temporal state, evidence
  and processed-event receipts. Gzip only; the decompressed bytes are exactly
  the research archive member new/raw/later.json.
- The manifest records the source, digest, checkpoint inventory, verified
  replay chain and eight corrected-recall probes. The source archive retains
  the parent and matching 971-transaction WAL, not an invented genesis log.

To restore in a **detached** runtime, decompress to a separate file and use
BrainRuntime.RestoreCheckpoint. Run the default-build regression:

    go test ./services/ai/runtime -run '^TestPackagedIntegratedBrain$' -count=1 -v

This regression authenticates the bytes, restores and reserializes the complete
checkpoint byte for byte, and reruns the eight corrected recall cases through
native CognitiveProcess and CognitiveThink without research tags.

**Production activation is deliberately not implicit.** This research
checkpoint has no complete genesis journal/prefix anchor. The current
production installer requires precisely that prefix. The old embedded A–E1
bundle and existing installations are preserved. Do not copy this file over a
serving checkpoint, splice unrelated WALs, reset its sequence, discard its
receipts, or bypass the production recovery checks. A separately validated
storage migration is required before using this state as the automatically
installed serving Brain. Its native neural capabilities may be used in
detached continuation and verified research now.
