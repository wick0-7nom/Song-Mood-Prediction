# ============================================================
# Song Mood Classification Project
# mood_lexicon.py - keyword / phrase lexicon for 8 moods
#
# Each mood has:
#   phrases (4 pts)  multi-word expressions
#   strong  (3 pts)  words that clearly signal the mood
#   medium  (2 pts)  typical words
#   weak    (1 pt)   supporting words
# Words are written in base form; inflections (-s, -ed, -ing)
# are matched automatically.
# ============================================================

MOOD_LEXICON = {

    "Happy": {
        "phrases": [
            "so happy", "feel so good", "feeling good", "good time",
            "good vibes", "best day", "on top of the world",
            "having fun", "make me smile", "put a smile",
            "sun is shining", "good mood", "living my best life",
            "walking on sunshine", "happy ever after"],
        "strong": [
            "happy", "happiness", "joy", "joyful", "cheerful", "delight",
            "bliss", "blissful", "celebrate", "celebration", "laughter",
            "sunshine", "euphoria", "glad", "thrilled", "smiling"],
        "medium": [
            "smile", "laugh", "fun", "good", "wonderful", "amazing",
            "paradise", "bright", "sunny", "cheer", "grin", "lucky",
            "blessed", "grateful", "thankful", "yay", "hooray",
            "treasure", "winner", "party"],
        "weak": ["sun", "great", "nice", "play", "enjoy", "bounce",
                 "giggle", "pretty", "sweet", "perfect"],
    },

    "Sad": {
        "phrases": [
            "broken heart", "heart is broken", "heart broke",
            "tears in my eyes", "cry myself to sleep", "all alone",
            "feel so alone", "lost without you", "can't stop crying",
            "falling apart", "nothing left", "miss you", "missing you",
            "i'm sorry", "never coming back", "tears fall",
            "wish you were here", "gone forever", "say goodbye",
            "left me alone", "no one cares"],
        "strong": [
            "heartbreak", "heartbroken", "sorrow", "grief", "despair",
            "miserable", "devastated", "weeping", "depressed",
            "depression", "suffer", "suffering", "agony", "mourn",
            "hopeless", "lonely", "loneliness", "tragic", "misery"],
        "medium": [
            "cry", "tear", "sad", "sadness", "alone", "hurt", "pain",
            "broken", "empty", "regret", "sorry", "lonesome", "lost",
            "dying", "die", "death", "grave", "ache", "bleed",
            "numb", "darkness", "gloom", "heavy"],
        "weak": ["goodbye", "gone", "miss", "dark", "cold", "leave",
                 "left", "wound", "scar", "blue", "rain", "fade",
                 "fall", "fell", "break", "broke", "ghost", "silence"],
    },

    "Energetic": {
        "phrases": [
            "turn it up", "turn up", "let's go", "get up", "jump around",
            "all night long", "dance all night", "on fire", "set it off",
            "pump it up", "hands up", "make some noise", "go crazy",
            "can't stop", "out of control", "feel the beat",
            "move your body", "wild night", "party all night",
            "never slow down", "bring the house down", "get loud"],
        "strong": [
            "adrenaline", "unstoppable", "electric", "explosive",
            "energy", "energetic", "pumping", "rave", "dancefloor",
            "bass", "banger", "wild", "invincible", "ignite"],
        "medium": [
            "dance", "dancing", "party", "club", "jump", "loud",
            "crazy", "fire", "run", "running", "race", "racing",
            "rock", "bounce", "move", "shake", "scream", "beat",
            "speed", "fast", "rush", "tonight", "boom", "shout",
            "dj", "hype", "lit", "blast", "pound"],
        "weak": ["go", "ride", "drive", "hot", "burn", "move", "power",
                 "crowd", "floor", "stage", "club", "high", "up",
                 "rhythm", "groove", "stomp", "clap"],
    },

    "Relaxing": {
        "phrases": [
            "take it easy", "take it slow", "slow down", "peace of mind",
            "close your eyes", "drift away", "let it be", "go to sleep",
            "fall asleep", "breathe in", "breathe out", "so peaceful",
            "calm down", "lay down", "lie down", "rest your head",
            "quiet night", "soft and slow", "float away", "easy now",
            "all is calm", "gentle breeze"],
        "strong": [
            "peaceful", "serene", "serenity", "tranquil", "calm",
            "relax", "relaxed", "lullaby", "soothing", "mellow",
            "meditate", "gentle", "slumber", "stillness", "restful"],
        "medium": [
            "peace", "quiet", "slow", "sleep", "dream", "breathe",
            "soft", "easy", "float", "drift", "breeze", "ocean",
            "river", "moonlight", "lazy", "whisper", "hush", "rest",
            "cradle", "sway", "wave", "lake", "silent", "silence"],
        "weak": ["night", "moon", "stars", "star", "sky", "rain",
                 "wind", "sea", "sand", "beach", "dawn", "morning",
                 "blanket", "warm", "still", "comfort", "tender"],
    },

    "Romantic": {
        "phrases": [
            "fall in love", "falling in love", "in love with you",
            "love of my life", "you're my everything", "hold me close",
            "hold you close", "kiss me", "kiss you", "be mine",
            "my one and only", "can't live without you",
            "stay with me", "in your arms", "i love you",
            "love you forever", "take my hand", "marry me",
            "my heart is yours", "you are the one", "want you",
            "need you", "all i want is you", "your lips", "your touch"],
        "strong": [
            "romance", "romantic", "soulmate", "sweetheart", "beloved",
            "darling", "adore", "cherish", "passion", "passionate",
            "desire", "devotion", "affection", "intimate", "seduce",
            "lover", "valentine", "infatuated"],
        "medium": [
            "love", "kiss", "kissing", "embrace", "touch", "hold",
            "heart", "baby", "babe", "honey", "beautiful", "forever",
            "lips", "tender", "sweet", "angel", "gorgeous", "lovely",
            "crush", "wedding", "marry", "bride", "ring", "date"],
        "weak": ["body", "eyes", "mine", "yours", "together", "arms",
                 "close", "feel", "baby", "girl", "boy", "smile",
                 "dance", "night", "tonight", "want", "need", "skin"],
    },

    "Angry": {
        "phrases": [
            "full of rage", "shut up", "back off", "fed up",
            "sick of", "i hate you", "hate you", "go to hell",
            "burn it down", "i'm done", "had enough", "stay away",
            "you lied", "so mad", "how dare you", "screw you",
            "fight back", "watch your back", "bring it on",
            "don't mess", "nothing to lose"],
        "strong": [
            "rage", "furious", "fury", "angry", "anger", "hatred",
            "revenge", "wrath", "enemy", "enemies", "kill", "murder",
            "violent", "violence", "destroy", "bastard", "betrayal",
            "betray", "vengeance", "hostile"],
        "medium": [
            "hate", "mad", "fight", "war", "blood", "liar", "lie",
            "hell", "scream", "damn", "bullshit", "devil", "curse",
            "bitter", "poison", "gun", "shoot", "attack", "beat",
            "enough", "punch", "smash", "break", "slam", "crush",
            "fuck", "fucking", "shit", "bitch", "ass", "stupid",
            "snake", "fake", "traitor", "cheat", "cheater"],
        "weak": ["pain", "dead", "burn", "cold", "evil", "dark",
                 "knife", "weapon", "mess", "trouble", "demon",
                 "fire", "jealous", "worse", "wrong", "blame"],
    },

    "Nostalgic": {
        "phrases": [
            "back then", "long ago", "remember when", "used to",
            "those days", "good old days", "years ago", "old days",
            "when we were young", "growing up", "grew up",
            "back in the day", "take me back", "memory lane",
            "turn back time", "yesterday", "way back", "old school",
            "the way we were", "time flies", "feels like yesterday",
            "childhood", "hometown", "remind me of"],
        "strong": [
            "nostalgia", "nostalgic", "memory", "memories", "remember",
            "reminisce", "childhood", "yesteryear", "bygone",
            "vintage", "souvenir", "reunion", "homesick", "yore"],
        "medium": [
            "yesterday", "past", "youth", "young", "old", "years",
            "ago", "recall", "remind", "photograph", "picture",
            "album", "hometown", "forgotten", "once", "before",
            "classic", "retro", "summers", "autumn", "faded",
            "treasured", "diary", "letters", "kid", "kids", "school"],
        "weak": ["time", "days", "back", "again", "home", "home",
                 "used", "then", "since", "ever", "long", "younger",
                 "summer", "grow", "grew", "sixteen", "seventeen"],
    },

    "Hopeful": {
        "phrases": [
            "keep going", "keep on", "never give up", "don't give up",
            "better days", "brighter days", "light at the end",
            "new beginning", "start over", "rise up", "i believe",
            "have faith", "keep the faith", "one day", "someday",
            "tomorrow will", "gonna be okay", "it's gonna be alright",
            "hold on", "stand up", "get through", "find a way",
            "dare to dream", "better tomorrow", "chase my dreams",
            "new day", "i will survive", "stronger than"],
        "strong": [
            "hope", "hopeful", "faith", "believe", "optimism",
            "optimistic", "courage", "brave", "inspire", "inspired",
            "overcome", "survive", "survivor", "resilient", "heal",
            "healing", "redemption", "salvation", "triumph"],
        "medium": [
            "dream", "tomorrow", "future", "light", "rise", "shine",
            "stronger", "better", "begin", "beginning", "fly", "free",
            "freedom", "wish", "pray", "prayer", "trust", "chance",
            "possible", "someday", "wings", "sunrise", "climb",
            "mountain", "conquer", "grow", "strength", "victory"],
        "weak": ["new", "try", "will", "can", "learn", "change",
                 "find", "alive", "tonight", "morning", "believe",
                 "reach", "higher", "stand", "stay", "keep", "ready"],
    },
}
