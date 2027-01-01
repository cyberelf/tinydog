"""Deployment contract. The model budget includes the entire TFLite file and packed readout."""

BUDGETS = (32, 64, 128, 256)
# Four convolutions, output channels per time bin, temporal hidden units.
WIDTHS = {
    32: (8, 16, 16, 24, 20, 24),
    64: (12, 16, 32, 40, 32, 40),
    128: (16, 32, 40, 64, 48, 56),
    256: (24, 40, 64, 96, 64, 80),
}
KERNELS = ((6, 4), (4, 4), (3, 4), (4, 4))
STRIDES = ((4, 2), (2, 2), (1, 2), (2, 2))
PAST = 6


def readout_bytes(h, r, past=PAST):
    return r * (6 + past) * h + 7 * r + 8 * (r + 7)


DEEP = {
    32: (8, 8, 12, 16, 16, 16, 20, 24),
    64: (8, 12, 16, 24, 24, 32, 32, 40),
    128: (12, 16, 24, 32, 48, 56, 40, 48),
    256: (16, 24, 40, 48, 64, 80, 64, 72),
}


def layout(widths):
    if len(widths) == 6:
        return (KERNELS, STRIDES, 1, (2, 4))
    assert len(widths) == 8
    return (
        [(4, 4), (4, 4), (3, 3), (4, 4), (3, 3), (4, 4)],
        [(2, 2), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2)],
        2,
        (4, 4),
    )
