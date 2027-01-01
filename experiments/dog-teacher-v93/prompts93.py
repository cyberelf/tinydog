"""Fixed English query bank. Classes describe sounds, without filenames or metadata."""

QUERIES = {
    "dog": ("Dog", "A dog makes a sound.", "The sound of a dog in a room."),
    "bark": (
        "Bark",
        "Dog barking",
        "A dog barks.",
        "A dog barking in the distance.",
        "A short, sharp dog bark.",
        "A dog barking repeatedly.",
    ),
    "yip": (
        "Yip",
        "A small dog yapping.",
        "A puppy yelps.",
        "High pitched barking from a dog.",
    ),
    "howl": ("Howl", "A dog howls.", "Dogs baying."),
    "whine": (
        "Whimper (dog)",
        "Dog whimpering",
        "A dog whines.",
        "A puppy crying softly.",
    ),
    "growl": ("Growling", "A dog is growling.", "A dog snarls."),
    "pant": (
        "Pant",
        "Dog panting",
        "A dog panting rapidly.",
        "A dog breathing heavily.",
    ),
    "sniff": ("A dog sniffs.", "A dog snorting.", "A dog breathing through its nose."),
    "lick": ("A dog licking.", "A dog drinking water.", "A dog eating."),
    "move": (
        "A dog shaking its body.",
        "Dog claws tapping on the floor.",
        "Jingling of a dog collar.",
    ),
    "cat": (
        "Cat",
        "Cat meowing",
        "A cat meows.",
        "A cat purrs.",
        "A cat hisses.",
        "A kitten mewing.",
        "A cat growling.",
    ),
    "other": (
        "Birds chirping",
        "A rooster crows.",
        "A pig grunts.",
        "A sheep bleats.",
        "A horse neighs.",
        "A frog croaks.",
        "An animal making a sound.",
    ),
    "breath": (
        "Human breathing",
        "A person breathes heavily.",
        "A human panting.",
        "A person snoring.",
        "A person sniffing.",
        "A person gasping.",
    ),
    "cough": (
        "A person coughing.",
        "A person sneezing.",
        "A person clears their throat.",
        "A person grunts.",
    ),
    "speech": (
        "Speech",
        "A person speaking",
        "People talking.",
        "A man shouts.",
        "A woman shouting.",
        "A child talking.",
        "Someone imitating a dog.",
    ),
    "emotion": (
        "A person laughing.",
        "A baby crying.",
        "A child screaming.",
        "A person crying.",
        "A high pitched human squeal.",
    ),
    "impact": (
        "A knock on a door.",
        "A door closing.",
        "Something hitting the floor.",
        "Dishes clattering.",
        "A hand clap.",
        "Footsteps.",
    ),
    "indoor": (
        "A squeaky toy.",
        "Water running.",
        "A vacuum cleaner.",
        "A bell ringing.",
        "Rustling.",
        "A squeaking door.",
        "An electric appliance.",
    ),
    "outdoor": (
        "Wind noise.",
        "A car horn.",
        "An engine running.",
        "Traffic noise.",
        "A siren.",
    ),
    "background": (
        "Silence",
        "Background noise",
        "Quiet indoor ambience.",
        "A recording with a noisy background.",
    ),
}
LABELS = tuple(QUERIES)
PROMPTS = tuple(item for group in QUERIES.values() for item in group)
FAMILY = tuple(i for i, group in enumerate(QUERIES.values()) for _ in group)
if len(set(PROMPTS)) != len(PROMPTS):
    raise ValueError("duplicate query")
