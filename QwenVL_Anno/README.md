# IDEA Text Annotations

This directory vendors the modality-specific captions released with
[IDEA](https://github.com/924973292/IDEA/tree/main/QwenVL_Anno) for RGBNT201,
RGBNT100, and MSVR310. The files were copied from IDEA commit
`4e655208e4f3dcf6650ea4236e9be8387c1891fd`.

LAMP uses these files automatically when the corresponding dataset directory
does not contain its own `text/` directory. A dataset-local `text/` directory
takes precedence, which preserves compatibility with the original data layout.

The annotations are redistributed under IDEA's MIT License; see
[`LICENSE_IDEA`](LICENSE_IDEA). If you use them, please also cite IDEA as
requested by its authors.
