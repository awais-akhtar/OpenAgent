"""Shared tensor projection bookkeeping for model-family vision encoders."""


def projection(ops, weights, values, name):
    """Apply one checkpoint-named linear projection with its optional bias."""
    weight = weights[name + ".weight"]
    return ops.linear(
        values, weight.reshape(weight.shape[0], -1), weights.get(name + ".bias")
    )
