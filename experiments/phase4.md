# Phase 4 — data acquisition, before training

Backlog: QMI-007, IN PROGRESS. Reviewed source(s): https://medicaldecathlon.com/dataaws/; https://github.com/Project-MONAI/tutorials/blob/main/3d_segmentation/spleen_segmentation_3d.ipynb.

## Plan
Pin published source URI, publisher-checksum and download size ceiling. Verify MD5 against source metadata, record local SHA-256, refuse corrupt existing files and require explicit data-terms confirmation. All datasets stay in ignored local data directories. Official archive MD5 from MONAI; 41 labelled images/masks only, excluding the unlabelled challenge test set. Fixed 29/6/6 split using an explicit case-ID proxy, not verified patient identity. NIfTI geometry checks and voxel budget still apply during training.

## Reproduce
Review source terms and original source attribution before confirming:

```bash
python -m qmi.acquire msd-spleen --confirm-data-terms
```

If network access fails, download the original file from the provider on your own machine and add `--local-file /path/to/original-file`. Only a matching published checksum will be accepted.

After verification, the next local pilot command is:
```bash
qmi run segment --manifest data/msd-spleen/labelled/manifest.json --output runs/spleen
```

Replace the SHA-256 placeholder with the printed hash if applicable. These are pilot baselines, not clinical validation.

## Verification and adversarial review
Local fixture tests: 14 passed, 3 optional skipped. Real data not acquired in this environment; no measured medical results. At least one official Zenodo request returned HTTP 403. MD5 is only for publisher integrity matching, not cryptographic authenticity; SHA-256 records the local bytes. Official split counts and exact duplicate screening do not establish patient independence. Terms confirmation is an explicit human decision; original dataset sources and attribution requirements still apply. Avoid clinical conclusions, treat unseen labels and external evaluation as separate gates. Complete real-data runs and inspect failures before progressing.
