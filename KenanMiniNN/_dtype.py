from KenanMiniNN._backend import xp


def resolve_dtype(
    data: object,
    dtype: xp.dtype | type | str | None = None,
) -> xp.dtype:
    """Resolve the default or explicitly requested NumPy dtype."""
    if dtype is not None:
        return xp.dtype(dtype)

    source_dtype = xp.asarray(data).dtype
    if source_dtype.kind == "f":
        return xp.dtype(xp.float32)
    if source_dtype.kind in "iu":
        return xp.dtype(xp.int64)
    return source_dtype
