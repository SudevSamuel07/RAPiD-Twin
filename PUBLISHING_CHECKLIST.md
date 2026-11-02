# Public GitHub Publishing Checklist

- [ ] Review the exact files staged for public upload.
- [ ] Confirm notebook outputs do not contain tokens, credentials, private paths, or personal records.
- [ ] Exclude `datasets/kaggle.json`; rotate its token only if it was exposed publicly or to an untrusted party.
- [ ] Run content-level secret scanning over every file to be published.
- [ ] Verify dataset licences, redistribution rights, and citations.
- [ ] Exclude raw datasets, wearable exports, participant-level files, archives, caches, and model checkpoints by default.
- [ ] Review notebook metadata, outputs, embedded base64 content, and absolute paths.
- [ ] Reconcile checkpoint-to-code versions before distributing model weights.
- [ ] Validate the dependency manifest in a clean environment only after separate approval.
- [ ] Confirm README links, architecture diagram, result caveats, and medical disclaimer.
- [ ] Review full staged diff and Git status.
- [ ] Obtain explicit approval before creating the initial commit and separate explicit approval before publishing/pushing project files.
