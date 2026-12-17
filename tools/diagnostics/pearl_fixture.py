"""Synthetic public V4 job, for isolated inference and proof tests only."""


def offline_work():
    from guipilot.quant.pearl_ops import Work
    return Work(bytes.fromhex(
        "000000208d3605201483db72250faa2cc546dd3faaac17e97f83112fb06e900c09376d32a021"
        "727a5c3a4fa128ce933b7eb7f6ff5ad69b5f9aefec5f99d4f0127b71f13100cf206b0000011e"), bytes.fromhex(
        "000000209214e63d3a7e38362d14a6e66634aff547f6b38f43db17e7f459d0acff54797a"
        "7d9bf41d38b2bf4ac847a5c165d904c7b326b9009ba01c9d496372f8a8124d4caecd206b"
        "0000011e824c79e0393f5b56c3c8ed8fc1a41a0634da6ddbd8fe2c6fb48da239bf27af86"), 1)
