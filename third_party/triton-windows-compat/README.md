# triton-windows compat metadata

`liger-kernel` depends on the Python distribution name `triton`.

On Windows, the usable package is `triton-windows`, which provides the
`triton` import module but not the `triton` distribution metadata name. This
small local package provides only metadata for `triton==3.7.0` and depends on
`triton-windows==3.7.0.post26`.

It intentionally installs no Python package files, so it does not overwrite the
real `site-packages/triton` module provided by `triton-windows`.
