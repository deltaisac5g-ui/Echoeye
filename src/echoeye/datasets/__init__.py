"""Phase 2 — measured-dataset ingestion (read-only external recordings).

These datasets are not the synthetic 5G-NR chain of S1–S9. Every artifact
built from them must carry a source tag and the domain-gap note.
"""

from echoeye.datasets.kth import (
    KTH_AZIMUTH_SAMPLES,
    KTH_BANDWIDTH_HZ,
    KTH_DOMAIN_GAP_NOTE,
    KTH_FC_HZ,
    KTH_FS_SLOW_HZ,
    KTH_LABELS,
    KTH_PRF_HZ,
    KTH_RANGE_CELLS,
    KTH_RANGE_RESOLUTION_M,
    KTH_SEGMENT_DURATION_S,
    KTH_SOURCE,
    KTH_SPLITS,
    KthRangeDoppler,
    KthSample,
    build_manifest,
    doppler_spectrum,
    iter_samples,
    load_kth,
    range_doppler,
    restricted_load_object_npy,
)

__all__ = (
    "KTH_AZIMUTH_SAMPLES",
    "KTH_BANDWIDTH_HZ",
    "KTH_DOMAIN_GAP_NOTE",
    "KTH_FC_HZ",
    "KTH_FS_SLOW_HZ",
    "KTH_LABELS",
    "KTH_PRF_HZ",
    "KTH_RANGE_CELLS",
    "KTH_RANGE_RESOLUTION_M",
    "KTH_SEGMENT_DURATION_S",
    "KTH_SOURCE",
    "KTH_SPLITS",
    "KthRangeDoppler",
    "KthSample",
    "build_manifest",
    "doppler_spectrum",
    "iter_samples",
    "load_kth",
    "range_doppler",
    "restricted_load_object_npy",
)
