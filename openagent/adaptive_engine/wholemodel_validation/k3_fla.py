"""Raw FLA candidate caches with an explicit forward MLA comparison view."""

import numpy as np

from .k3 import (
    config_from_mapping,
    indexed,
    checked_leaf,
)
from .k3_vendor import vendor_cache_schema


class K3FLACacheReader:
    """Keep full convolution buffers and transposed recurrent storage intact.

    MLA is a forward projection through the candidate's selected arithmetic,
    not an inverse reconstruction of publisher state or a parity certificate.
    """

    requires_raw_evidence = True

    def __init__(self, config, schema):
        self.config = config_from_mapping(config)
        if dict(schema) != vendor_cache_schema(self.config.layer_types):
            raise ValueError("complete raw-FLA/expanded-MLA cache schema required")
        self.evidence_schema = dict(schema)
        for i, kind in enumerate(self.config.layer_types):
            if kind == "mla":
                self.evidence_schema.update(
                    {
                        f"layer.{i}.{name}": i
                        for name in ("latent", "rotary_key", "projection_weight")
                    }
                )
        self.empty_evidence_shapes = {}
        if self.config.rope == 0:
            self.empty_evidence_shapes = {
                f"layer.{i}.rotary_key": [1, None, 0]
                for i, kind in enumerate(self.config.layer_types)
                if kind == "mla"
            }

    def _read(self, context):
        from ..k3_execution.executor import K3Execution, K3Snapshot
        from ..k3_execution.fla_mixer import FLAMixerSnapshot

        c, model, snapshot = self.config, context.model, context.cache
        if type(model) is not K3Execution or type(snapshot) is not K3Snapshot:
            raise ValueError("actual K3 executor snapshot required")
        if (
            model.config != c
            or snapshot.identity != model._identity
            or snapshot.position != context.position
            or model.position != context.position
            or context.position <= 0
            or model._arithmetic is None
        ):
            raise ValueError("occupied BF16 K3 snapshot owner/position mismatch")
        n = context.position
        kda = indexed(
            snapshot.kda, {i for i, t in enumerate(c.layer_types) if t == "kda"}, "KDA"
        )
        mla = indexed(
            snapshot.mla, {i for i, t in enumerate(c.layer_types) if t == "mla"}, "MLA"
        )
        raw = {"position": np.asarray(n, dtype=np.int64)}
        evidence = dict(raw)
        for i, state in kda.items():
            if (
                type(state) is not FLAMixerSnapshot
                or state.position != n
                or state.identity != model._kda[i].identity
                or model._kda[i].position != n
                or len(state.convolution) != 3
            ):
                raise ValueError("raw FLA snapshot identity/geometry mismatch")
            prefix = f"layer.{i}."
            raw[prefix + "recurrent"] = checked_leaf(
                state.recurrent,
                (1, c.kda_heads, c.kda_dim, c.kda_dim),
                prefix + "recurrent",
            )
            for name, buffer in zip(("conv_q", "conv_k", "conv_v"), state.convolution):
                raw[prefix + name] = checked_leaf(
                    buffer, (1, c.kda_heads * c.kda_dim, c.kernel), prefix + name
                )
            evidence.update(
                {name: value for name, value in raw.items() if name.startswith(prefix)}
            )
        for i, pages in mla.items():
            cache = model._mla[i]
            if cache.length != n or not pages:
                raise ValueError("occupied MLA pages required")
            required = n * (
                c.heads * (c.nope + c.rope + c.value) * 16 + (c.kvrank + c.rope) * 8
            )
            if required > model._arithmetic.max_bytes:
                raise MemoryError(
                    "comparison projection exceeds explicit arithmetic budget"
                )
            rows = []
            for j, page in enumerate(pages):
                if (
                    page.ndim != 2
                    or not 1 <= len(page) <= cache.page_tokens
                    or j < len(pages) - 1
                    and len(page) != cache.page_tokens
                ):
                    raise ValueError("invalid occupied MLA page extent")
                rows.append(
                    checked_leaf(page, (len(page), c.kvrank + c.rope), "MLA page")
                )
            if sum(len(row) for row in rows) != n:
                raise ValueError("MLA page count differs from prefix")
            joined = np.concatenate(rows)
            prefix = f"layer.{i}."
            weight = model._weights[
                f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
            ]
            expanded = np.stack(
                [model._matrix(weight, row[: c.kvrank]) for row in joined]
            )
            expanded = expanded.reshape(n, c.heads, c.nope + c.value)
            key = np.empty((n, c.heads, c.nope + c.rope), np.float32)
            key[:, :, : c.nope] = expanded[:, :, : c.nope]
            key[:, :, c.nope :] = joined[:, None, c.kvrank :]
            raw[prefix + "key"] = key.transpose(1, 0, 2)[None]
            raw[prefix + "value"] = expanded[:, :, c.nope :].transpose(1, 0, 2)[None]
            evidence.update(
                {
                    prefix + "latent": joined[None, :, : c.kvrank],
                    prefix + "rotary_key": joined[None, :, c.kvrank :],
                    prefix + "projection_weight": weight.copy(),
                    prefix + "key": raw[prefix + "key"],
                    prefix + "value": raw[prefix + "value"],
                }
            )
        return raw, evidence

    def __call__(self, context):
        return self._read(context)[0]

    def evidence(self, context):
        return self._read(context)[1]
