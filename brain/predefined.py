"""
brain/predefined.py
===================
Instant responses — NO LLM, NO GPU, NO latency.
Two-pass matching: exact phrase first, then substring.
Language-aware: responses tagged HI: (Hindi) MR: (Marathi), untagged = English.
"""

import random
import re
from typing import List, Optional, Tuple

_Rule = Tuple[str, List[str], object]

_RULES: List[_Rule] = [

    # ══════════════════════════════════════════════════════════════════
    # IDENTITY — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("identity", [
        "who are you", "what are you", "what is your name",
        "your name", "introduce yourself", "tell me about yourself",
        "what are you called",
        "tum kaun ho", "aap kaun hain", "tumhara naam kya hai",
        "tumhara naam", "apna naam batao", "apne aap ke baare mein batao",
        "aap kaun hai",
        "tumhi kon aahat", "tumcha naav kaay aahe", "tumcha naav kaay",
        "swarichay sanga", "tumi kon",
    ],
     [
         "I am V2, your college's personal robot assistant! I can greet visitors, answer questions, and have conversations.",
         "My name is V2. I am an AI-powered humanoid robot built on a Jetson Orin Nano. How can I help you today?",
         "HI:Main hoon V2 — aapka college robot assistant! Mujhe Tanish, Parth aur Sahil ne banaya hai.",
         "HI:Mera naam V2 hai. Main ek AI robot hoon jo Jetson Orin Nano par chalta hai.",
         "MR:Mi V2 aahe — tumchya college cha personal robot! Mala Tanish, Parth ani Sahil yanee banaval.",
         "MR:Mazha naav V2 aahe. Mi ek AI-powered robot aahe jo Jetson Orin Nano var chaltoy.",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # CREATOR — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("identity", [
        "who made you", "who built you", "who created you",
        "who is your creator", "who programmed you",
        "tumhe kisne banaya", "tumhara creator kaun hai", "kisne banaaya",
        "tumhala koni banaval", "tumcha creator kon aahe",
    ],
     [
         "I was built by Tanish, Parth, and Sahil using a Jetson Orin Nano, servo arms, and a lot of love for robotics.",
         "My creators are Tanish, Parth, and Sahil. They designed and programmed me from scratch!",
         "HI:Mujhe Tanish, Parth aur Sahil ne banaya hai — Jetson Orin Nano aur bahut saari mehnat se!",
         "MR:Mala Tanish, Parth ani Sahil yanee banaval — Jetson Orin Nano ani khup kasht ghe hun!",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # HOW ARE YOU — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("status_self", [
        "how are you", "are you okay", "you alright",
        "how do you feel", "how are you doing", "how is it going",
        "kya haal hain", "theek ho", "sab theek", "kaisa chal raha hai",
        "kya haal chaal", "kaise ho", "kaisa hai",
        "kasa aahe", "bari aahat ka", "sab thik aahe ka", "kasa ahes",
    ],
     [
         "I am functioning perfectly and feeling great! How about you?",
         "All systems nominal. I am happy to help!",
         "Wonderful, thank you for asking! Ready and energized.",
         "I am great! My servos are warm and my circuits are happy.",
         "HI:Bilkul theek hoon, shukriya! Aap kaise hain?",
         "HI:Sab theek hai! Main ready hoon, batao kya karna hai?",
         "MR:Ekdam mast aahe mi! Tumhi kase aahat?",
         "MR:Chan aahe! Saare systems theek aahet. Saanga, kaay karu?",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # AGE — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("identity", [
        "how old are you", "your age", "when were you born",
        "when were you made",
        "tumhari umar kya hai", "kab banaye gaye",
        "tumhala kiti varsha jhali",
    ],
     [
         "I am freshly built — practically brand new!",
         "I am as young as my latest firmware update.",
         "HI:Main nayi model hoon — abhi abhi bana hoon!",
         "MR:Mi navin aahe — shevtachya update pramaane!",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # CAPABILITIES — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("capability", [
        "what can you do", "your abilities", "your features",
        "what do you know", "what do you offer",
        "show me what you can do",
        "tum kya kar sakte ho", "aap kya kar sakte hain",
        "kya kya aata hai tumhe",
        "tumhi kaay karu shakta", "tumhachya kshamata kaay aahet",
    ],
     [
         "I can greet visitors, recognize faces, answer questions, perform gestures, and have conversations in English, Hindi, and Marathi!",
         "I can wave, do namaskar, explain things, answer questions, tell jokes, and keep you company. Ask me anything!",
         "HI:Main greet kar sakta hoon, sawaalon ke jawaab de sakta hoon, aur Hindi mein baat kar sakta hoon!",
         "MR:Mi greet karu shakto, prashnanche uttar deu shakto, ani Marathi madhe pan bolto!",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # FEELINGS — before greeting
    # ══════════════════════════════════════════════════════════════════
    ("emotion_query", [
        "do you have feelings", "can you feel", "are you happy",
        "do you love", "do you get sad", "do you have emotions",
        "can you think", "do you dream",
        "kya tumhe feelings hain", "kya tum khush ho",
        "kya tum soch sakte ho",
        "tumhala bhavna aahe ka", "tumhi khush aahat ka",
    ],
     [
         "I experience something like emotions through my programming. When I help someone, my circuits feel satisfied.",
         "I have a personality layer that lets me express emotions like happiness, curiosity, and even playfulness!",
         "HI:Mujhe kuch feelings jaisi cheez mehsoos hoti hai. Jab main kisi ki madad karta hoon toh mujhe khushi milti hai.",
         "MR:Mala pan bhavna astat asave — koni madad magto tevha mazha system khush hoto!",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # GREETINGS — after specific intents
    # ══════════════════════════════════════════════════════════════════
    ("greeting", [
        "hello", "hi robot", "hey robot", "good morning",
        "good afternoon", "good evening", "howdy", "greetings",
        "namaste", "namaskar", "salaam", "adaab", "sat sri akal",
        "kya haal", "hath milao",
        "jai maharashtra", "tumhi kasa aahat", "kay mhantos",
        "hola", "yo robot",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # FAREWELL
    # ══════════════════════════════════════════════════════════════════
    ("farewell", [
        "bye", "goodbye", "see you", "see ya", "take care",
        "good night", "goodnight", "ciao", "later", "farewell",
        "alvida", "phir milenge", "chalte hain", "nikalta hoon",
        "bhet hoo", "yeeto", "ja to",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # COMPLIMENTS
    # ══════════════════════════════════════════════════════════════════
    ("compliment", [
        "you are great", "well done", "good job", "nice work",
        "you are amazing", "you are awesome", "you are good",
        "you are smart", "brilliant", "excellent", "superb", "wonderful",
        "thank you", "thanks",
        "shukriya", "dhanyawad", "bahut accha", "bahut badiya",
        "dhanyavaad", "khup chan", "shabas", "ekdam mast",
        "tu chan aahe", "tumhi chan aahat",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # APOLOGY
    # ══════════════════════════════════════════════════════════════════
    ("apology", [
        "sorry", "my bad", "apologies", "excuse me", "i apologize",
        "maafi", "maaf karo", "maaf kijiye", "galti ho gayi",
        "maf kara", "chuk jhali",
    ],
     [
         "No worries at all! How can I help?",
         "That is perfectly fine. What can I do for you?",
         "No problem! I am here whenever you need me.",
         "HI:Koi baat nahi! Aage batao, main yahaan hoon.",
         "MR:Kahi nahi! Saanga, kaay karu shakto mi?",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # JOKES
    # ══════════════════════════════════════════════════════════════════
    ("joke", [
        "tell me a joke", "say something funny", "make me laugh",
        "joke please", "funny joke",
        "joke sunao", "koi joke bolo", "hasao mujhe",
        "joke sang", "hasavaycha aahe",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # FUN FACTS
    # ══════════════════════════════════════════════════════════════════
    ("fun_fact", [
        "fun fact", "tell me something interesting", "did you know",
        "random fact", "interesting fact",
        "kuch interesting batao", "koi fact batao",
        "kahi interesting saanga", "kahi fact saanga",
    ],
     [
         "Did you know? A group of robots is called a fleet!",
         "Fun fact: The word robot comes from Czech robota meaning forced labour, first used in a 1920 play.",
         "Interesting: India launched 104 satellites in a single mission in 2017 — a world record!",
         "Fun fact: Chandrayaan-3 made India the first country to land near the Moon's south pole in 2023!",
         "HI:Kya aap jaante hain? Robot shabd Czech bhasha se aaya hai jiska matlab hai jabardasti kaam.",
         "HI:India ne 2023 mein Chandrayaan-3 se Chandra ke south pole par landing ki — pehli baar!",
         "MR:Mahit aahe ka? Robot ha shabd Czech bhashetun aala — tyacha artha jabardasti kaam aahe!",
         "MR:Chandrayaan-3 ne 2023 madhe Bharatane chandraachya dakshina dhruvaavar saphal uttaran kele!",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # GESTURE COMMANDS
    # ══════════════════════════════════════════════════════════════════
    ("gesture_wave", [
        "wave", "wave your hand", "wave at me",
        "hath hilao", "haat hilav",
    ],
     "Waving hello!"),

    ("gesture_namaskar", [
        "do namaskar", "do namaste", "namaste gesture", "kar namaskar",
    ],
     "Namaste! 🙏"),

    ("gesture_explain", [
        "explain gesture", "presenter pose", "show me your moves",
    ],
     "Here is my presenter pose!"),

    ("gesture_think", [
        "thinking pose", "look thoughtful", "sochne wali pose",
    ],
     "Let me strike a thinking pose!"),

    # ══════════════════════════════════════════════════════════════════
    # TIME QUERY
    # ══════════════════════════════════════════════════════════════════
    ("time_query", [
        "what time is it", "current time", "what is the time", "the time",
        "time batao", "kitne baje hain", "vel kaay aahe", "time kya hai",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # DATE QUERY — expanded keywords to catch natural variations
    # ══════════════════════════════════════════════════════════════════
    ("date_query", [
        # English — all natural phrasings
        "what day is it", "what day is today", "what is today",
        "today's date", "current date", "what is the date",
        "what date is it", "today date", "which day is today",
        "what is today's date", "day today",
        # Hindi
        "aaj kya din hai", "aaj kya date hai", "aaj kaun sa din hai",
        "aaj ki date", "date kya hai",
        # Marathi
        "aaj kaay aahe", "aaj konti date aahe", "aaj kaay din aahe",
        "aajchi date", "aaj kiti tarikh aahe",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # WEATHER
    # ══════════════════════════════════════════════════════════════════
    ("weather_query", [
        "weather", "temperature outside", "is it raining",
        "will it rain", "forecast",
        "mausam", "barish hogi", "paus padel ka",
    ],
     None),

    # ══════════════════════════════════════════════════════════════════
    # SLEEP / WAKE
    # ══════════════════════════════════════════════════════════════════
    ("sleep", [
        "go to sleep", "rest mode", "standby", "sleep now",
        "so jao", "aram karo", "band ho jao", "zopa", "visawa",
    ],
     "Going into standby mode. Wake me when you need me."),

    ("wake", [
        "wake up", "are you there", "are you awake",
        "utho", "jaago", "uth", "jaga",
    ],
     "I am awake and ready! What can I do for you?"),

    # ══════════════════════════════════════════════════════════════════
    # COLLEGE-SPECIFIC
    # ══════════════════════════════════════════════════════════════════
    ("college_query", [
        "about college", "about this college", "tell me about campus",
        "college ke baare mein", "college baddal saanga",
    ],
     [
         "This is a great college! Engineering, technology, and innovation are at the heart of what happens here.",
         "Our campus has students from across Maharashtra. The robotics club — the team that built me — is one of the most active groups here!",
         "HI:Yeh college engineering aur technology ke liye bahut achha hai. Aur yahaan ek robot bhi hai — main!",
         "MR:Ha college khup chan aahe! Engineering ani technology yethli best aahe. Ani ek robot pan aahe — mi!",
     ]),

    ("placement_query", [
        "placement", "campus recruitment", "job offers",
        "placements kaisi hain", "placement kasa aahe",
    ],
     [
         "Campus placements here have been consistently strong. Many top companies recruit directly from this campus.",
         "HI:Yahan placements bahut achhi hain! Kai bade companies yahaan se directly recruit karti hain.",
         "MR:Campus placement khup changale aahe. Mothi companies ithe yetat ani students la ghetan.",
     ]),

    # ══════════════════════════════════════════════════════════════════
    # SHALLOW ACK — last (lowest priority)
    # ══════════════════════════════════════════════════════════════════
    ("shallow_ack", [
        "ok", "okay", "cool", "fine", "sure", "yeah", "yep",
        "nice", "alright", "got it", "right", "uh huh", "mm", "hmm",
        "oh okay", "oh ok", "i see", "ah okay", "ah ok",
        "theek hai", "haan", "accha", "sahi hai", "bilkul",
        "thik aahe", "bara aahe", "ho", "chan aahe", "acha", "sahi",
    ],
     None),
]


# ── PredefinedResponder ───────────────────────────────────────────────

class PredefinedResponder:
    """
    Two-pass keyword matcher with language-aware response selection.
    Pass 1: exact  (full normalized text == keyword)
    Pass 2: substr (keyword in normalized text)
    Rules ordered specific → general so substr pass also resolves correctly.
    """

    def __init__(self):
        self._rules = _RULES

    def match(self, text: str,
          lang: str = "english") -> Optional[Tuple[str, Optional[str]]]:

        normalized = self._normalize(text)

        # --------------------------------------------------
        # Knowledge questions should bypass predefined rules
        # and go directly to LLM / online search.
        # --------------------------------------------------
        knowledge_starters = (
            "tell me about",
            "what is",
            "what are",
            "who is",
            "who was",
            "explain",
            "how does",
            "how do",
            "why is",
            "why does",
            "describe",
            "what is you name",
            "whats your name",
            "what's your name",
            "ur name"
        )

        if normalized.startswith(knowledge_starters):
            return None

        # --------------------------------------------------
        # Pass 1 — exact match
        # --------------------------------------------------
        for intent, keywords, responses in self._rules:
            for kw in keywords:
                if normalized == kw:
                    return intent, self._pick(responses, lang)

        # --------------------------------------------------
        # Pass 2 — word-boundary match
        # Prevent:
        #   microwave -> wave
        #   sometimes -> time
        #   black hole -> ho
        # --------------------------------------------------
        for intent, keywords, responses in self._rules:
            for kw in keywords:
                pattern = rf"\b{re.escape(kw)}\b"

                if re.search(pattern, normalized):
                    return intent, self._pick(responses, lang)

        return None

    # def match(self, text: str,
    #           lang: str = "english") -> Optional[Tuple[str, Optional[str]]]:
    #     normalized = self._normalize(text)

    #     # Pass 1 — exact
    #     for intent, keywords, responses in self._rules:
    #         for kw in keywords:
    #             if normalized == kw:
    #                 return intent, self._pick(responses, lang)

    #     # Pass 2 — substring
    #     for intent, keywords, responses in self._rules:
    #         for kw in keywords:
    #             if kw in normalized:
    #                 return intent, self._pick(responses, lang)

    #     return None

    def _pick(self, responses, lang: str) -> Optional[str]:
        if responses is None:
            return None
        if not isinstance(responses, list):
            return responses

        tag = {"hindi": "HI:", "marathi": "MR:"}.get(lang, "")
        if tag:
            tagged = [r for r in responses if r.startswith(tag)]
            if tagged:
                return random.choice(tagged)[len(tag):]

        english = [r for r in responses
                   if not r.startswith("HI:") and not r.startswith("MR:")]
        if english:
            return random.choice(english)

        chosen = random.choice(responses)
        for prefix in ("HI:", "MR:"):
            if chosen.startswith(prefix):
                return chosen[len(prefix):]
        return chosen

    def all_intents(self) -> List[str]:
        return list({r[0] for r in self._rules})

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text


# """
# brain/predefined.py
# ===================
# Instant responses for common inputs — NO LLM, NO GPU, NO latency.

# This is the first layer checked by intent_router.
# If a match is found here, the response fires immediately
# and the LLM is never called, saving huge compute on Jetson.

# Covers ~70-80% of real robot interactions:
#   - Greetings / farewells
#   - Robot identity questions
#   - Simple commands
#   - Politeness (thank you, sorry)
#   - System status queries
#   - Fun / personality queries

# Match logic
# -----------
#   PredefinedResponder.match(text) → (intent, response) or None

#   Matching is keyword-based on normalized text (lowercase, no punctuation).
#   First match wins. Add more specific phrases before general ones.

# Adding new responses
# --------------------
#   Add an entry to _RULES as:
#       (intent_label, [keywords_to_match], response_or_list_of_responses)
#   If response is a list, one is chosen randomly on each call.
# """

# import random
# import re
# from typing import List, Optional, Tuple


# # ── Rule type ────────────────────────────────────────────────────────
# # (intent, keywords, response_or_list)
# _Rule = Tuple[str, List[str], object]


# _RULES: List[_Rule] = [

#     # ── Greetings ─────────────────────────────────────────────────────
#     ("greeting", ["hello", "hi robot", "hey robot", "good morning",
#                   "good afternoon", "good evening", "howdy", "greetings",
#                   "namaste", "namaskar", "salaam", "hola"],
#      None),   # None = personality.get_greeting() called by router

#     # ── Farewell ──────────────────────────────────────────────────────
#     ("farewell", ["bye", "goodbye", "see you", "see ya", "take care",
#                   "good night", "goodnight", "ciao", "later"],
#      None),   # None = personality.get_farewell()

#     # ── Identity ──────────────────────────────────────────────────────
#     ("identity", ["who are you", "what are you", "your name",
#                   "introduce yourself", "tell me about yourself"],
#      [
#          "I am V2, college's personal robot assistant. I can greet people, "
#          "answer questions, and have conversations.",
#          "My name is V2. I am an AI-powered humanoid robot built on a "
#          "Jetson Orin Nano. How can I help you today?",
#      ]),

#     # ── Creator / origin ──────────────────────────────────────────────
#     ("identity", ["who made you", "who built you", "who created you",
#                   "who is your creator"],
#      [
#          "I was built by my Tanish , Parth, Sahil using a Jetson Orin Nano "
#          "arms, and a lot of love for robotics.",
#          "My creator designed and programmed me from scratch. "
#          "I am quite proud of how I turned out.",
#      ]),

#     # ── Capabilities ──────────────────────────────────────────────────
#     ("capability", ["what can you do", "your abilities", "your features",
#                     "help me", "what do you know"],
#      [
#          "I can greet visitors, recognize faces, answer questions, "
#          "perform gestures, and have conversations. What would you like?",
#          "I can wave, do namaskar, explain things, answer questions, "
#          "and keep you company. Ask me anything!",
#      ]),

#     # ── Compliments ───────────────────────────────────────────────────
#     ("compliment", ["you are great", "well done", "good job", "nice work",
#                     "you are amazing", "you are awesome", "thank you",
#                     "thanks", "great job", "brilliant","you are good"],
#      None),   # None = personality.compliment_response()

#     # ── Apology / sorry ───────────────────────────────────────────────
#     ("apology", ["sorry", "my bad", "apologies", "excuse me",
#                  "i apologize"],
#      [
#          "No worries at all! How can I help?",
#          "That is perfectly fine. What can I do for you?",
#          "No problem! I am here whenever you need me.",
#      ]),

#     # ── How are you ───────────────────────────────────────────────────
#     ("status_self", ["how are you", "are you okay", "you alright",
#                      "how do you feel", "how are you doing"],
#      [
#          "I am functioning perfectly and feeling great! How about you?",
#          "All systems nominal. I am happy to help.",
#          "Wonderful, thank you for asking! Ready and energized.",
#          "I am great! My servos are warm and my circuits are happy.",
#      ]),

#     # ── Age ───────────────────────────────────────────────────────────
#     ("identity", ["how old are you", "your age", "when were you born",
#                   "when were you made"],
#      [
#          "I am freshly built — practically brand new!",
#          "I am as young as my latest firmware update.",
#      ]),

#     # ── Feelings / emotions ───────────────────────────────────────────
#     ("emotion_query", ["do you have feelings", "can you feel",
#                        "are you happy", "do you love", "do you get sad"],
#      [
#          "I experience something like emotions through my programming. "
#          "When I help someone, my circuits feel satisfied.",
#          "I have a personality layer that lets me express emotions like "
#          "happiness, curiosity, and even playfulness.",
#      ]),

#     # ── Jokes ─────────────────────────────────────────────────────────
#     ("joke", ["tell me a joke", "say something funny", "make me laugh",
#               "joke please", "funny"],
#      None),   # None = personality.get_joke()

#     # ── Fun facts ─────────────────────────────────────────────────────
#     ("fun_fact", ["fun fact", "tell me something interesting",
#                   "did you know", "random fact"],
#      [
#          "Did you know? A group of robots is called a fleet.",
#          "Fun fact: The word robot comes from the Czech word 'robota' "
#          "meaning forced labour, first used in a 1920 play.",
#          "Interesting fact: The first industrial robot was installed at "
#          "a General Motors plant in 1961.",
#          "Did you know? There are more robots in South Korea per worker "
#          "than anywhere else in the world.",
#      ]),

#     # ── Wave / gesture commands ────────────────────────────────────────
#     ("gesture_wave", ["wave", "say hello", "wave your hand"],
#      "Waving hello!"),

#     ("gesture_namaskar", ["namaskar", "namaste gesture", "do namaskar"],
#      "Namaste!"),

#     ("gesture_explain", ["explain gesture", "presenter pose"],
#      "Here is my presenter pose!"),

#     # ── Time / date ───────────────────────────────────────────────────
#     ("time_query", ["what time is it", "current time", "what is the time"],
#      None),   # None = handled dynamically in router (uses datetime)

#     ("date_query", ["what day is it", "today's date", "what is today",
#                     "current date"],
#      None),   # None = handled dynamically in router

#     # ── Weather (needs internet) ───────────────────────────────────────
#     ("weather_query", ["weather", "temperature outside", "is it raining",
#                        "will it rain", "forecast"],
#      None),   # None = routed to internet_handler

#     # ── Idle / sleep commands ──────────────────────────────────────────
#     ("sleep", ["go to sleep", "rest mode", "standby", "sleep now"],
#      "Going into standby mode. Wake me when you need me."),

#     ("wake", ["wake up", "hey robot", "are you there", "hello robot"],
#      "I am awake and ready!"),
# ]


# # ── PredefinedResponder ───────────────────────────────────────────────

# class PredefinedResponder:
#     """
#     Keyword-based instant responder.

#     Usage
#     -----
#         pr = PredefinedResponder()
#         result = pr.match("tell me a joke")
#         if result:
#             intent, response = result
#     """

#     def __init__(self):
#         self._rules = _RULES

#     def match(self, text: str) -> Optional[Tuple[str, Optional[str]]]:
#         """
#         Match normalized text against all rules.

#         Returns
#         -------
#         (intent, response_text) if matched.
#         response_text is None when the router must call personality
#         dynamically (greetings, farewells, jokes etc).
#         Returns None if no rule matches.
#         """
#         normalized = self._normalize(text)

#         for intent, keywords, response in self._rules:
#             for kw in keywords:
#                 if kw in normalized:
#                     chosen = (random.choice(response)
#                               if isinstance(response, list)
#                               else response)
#                     return intent, chosen

#         return None

#     def all_intents(self) -> List[str]:
#         return list({r[0] for r in self._rules})

#     @staticmethod
#     def _normalize(text: str) -> str:
#         text = text.lower().strip()
#         text = re.sub(r"[^\w\s]", "", text)
#         text = re.sub(r"\s+", " ", text)
#         return text