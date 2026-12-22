"""Qwen4 media observation transport with its own complete QSA/PLE caches."""

from dataclasses import dataclass
import copy
from pathlib import Path
from . import qwen35_media
from .qwen35_media import (
    Qwen35MediaCase,
    Qwen35MediaSession,
    Qwen35MediaAdapter,
    build_media_candidate,
)
from .qwen4_publisher_caches import Qwen4PublisherCacheReader


@dataclass(frozen=True)
class Qwen4MediaCase(Qwen35MediaCase):
    fixture_schema = "openagent.qwen4-media-fixture.v1"


class Qwen4MediaSession(Qwen35MediaSession):
    reader_class = Qwen4PublisherCacheReader

    def _wrapper_class(self):
        from ..families.qwen4.qwen4_multimodal import Qwen4MultimodalDecoder

        return Qwen4MultimodalDecoder

    def _extra_cache_elements(self, position):
        c = self.reader.config
        indexers = sum(
            position * c.indexer_head_dim
            for kind in c.layer_types
            if kind != "linear_attention"
        )
        lexical = len(c.ple_layer_ids) * (
            (c.ngram_size - 1) * 2
            + c.hc_count * c.hidden_size * (c.ple_conv_kernel_size - 1) * c.ngram_size
        )
        return indexers + lexical + position * 8


class Qwen4MediaAdapter(Qwen35MediaAdapter):
    reader_class = Qwen4PublisherCacheReader
    session_class = Qwen4MediaSession


def create_candidate(*, offline_root, options):
    import inspect
    from .runner import pinned_artifacts
    from .adapters import resolve_callable
    from . import media_session
    from .media_session import require_source_pins

    root = Path(offline_root).resolve(strict=True)
    pins = pinned_artifacts({"artifacts": options["_artifact_pins"]}, root)
    loader = resolve_callable(options["decoder_factory"])
    source = inspect.getsourcefile(loader)
    if source is None:
        raise ValueError("inspectable original Qwen4 wrapper loader required")
    from ..families.qwen4.qwen4_multimodal import Qwen4MultimodalDecoder

    wrapper_source = inspect.getsourcefile(Qwen4MultimodalDecoder)
    if wrapper_source is None:
        raise ValueError(
            "inspectable original Qwen4 multimodal implementation required"
        )
    cache_reader_source = inspect.getsourcefile(Qwen4PublisherCacheReader)
    if cache_reader_source is None:
        raise ValueError("inspectable Qwen4 cache reader required")
    require_source_pins(
        pins,
        (
            source,
            wrapper_source,
            cache_reader_source,
            __file__,
            qwen35_media.__file__,
            media_session.__file__,
        ),
    )
    meta = copy.deepcopy(options["metadata"])
    if meta.get("authoritative") is True:
        raise ValueError("candidate cannot declare authoritative oracle identity")
    return build_media_candidate(
        Qwen4MediaAdapter,
        Qwen4PublisherCacheReader,
        "qwen4_exp_text",
        "Qwen4",
        "media metadata differs from executed Qwen4 geometry",
        loader=loader,
        root=root,
        meta=meta,
        options=options,
    )


def run_media_configuration(configuration, *, offline_root):
    return qwen35_media.run_media_configuration(
        configuration,
        offline_root=offline_root,
        label="Qwen4",
        schema_family="qwen4",
        case_class=Qwen4MediaCase,
    )


__all__ = [
    "Qwen4MediaCase",
    "Qwen4MediaSession",
    "Qwen4MediaAdapter",
    "create_candidate",
    "run_media_configuration",
]
