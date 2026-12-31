"""Investigate presence and conditional localization separately in Barkopedia."""

from learn13 import BASE, train

CASES = {
    "v13_voice": (["scene12"], "full", "dog"),
    "v13_bio": (["scene12", "eat13_scene", "aves13_scene"], "full", "dog"),
    "v13_dur": (["scene12", "eat13_scene", "aves13_scene"], "duration", "dog"),
    "b13_pos": (BASE, "conditional", "broad"),
    "b13_detail": (["basic", "skill12", "additional"], "edge", "broad"),
    "b13_sparse": (
        ["basic", "skill12", "additional", "eat13_local", "aves13_local"],
        "near",
        "broad",
    ),
}
if __name__ == "__main__":
    for name, (cols, style, target) in CASES.items():
        train(
            dict(
                name=name,
                parts=["strong"],
                style=style,
                target=target,
                dev=["valid"],
                cols=cols,
            )
        )
