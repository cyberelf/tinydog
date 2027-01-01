"""Planned V4 experiments. Shared by training, selection and the offline audit."""

# Each entry is (V2 hidden feature loss, negative multiplier, V2 logit loss).
RECIPES = {
    "control": (0.0, 1.0, 0.0),
    "mined": (0.0, 3.0, 0.0),
    "roomonly": (0.0, 3.0, 0.0),
    "transfer": (0.45, 1.0, 0.0),
    "both": (0.45, 3.0, 0.0),
    "soft": (0.45, 1.0, 0.3),
    "joint": (0.45, 3.0, 0.3),
    "overlay": (0.45, 3.0, 0.0),
}
PARTS = ("strong", "room", "strong4000", "room4000", "weak")
SEED = 202704
EPOCHS = 14
STEPS = 160
