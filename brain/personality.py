"""
brain/personality.py
====================
Controls HOW the robot speaks — tone, humor, fallbacks, personality flavor.
Supports English, Hindi, and Marathi responses throughout.

NEVER executes gestures, changes state, or calls motion.
Only returns strings. All execution happens in behavior/.

Responsibilities
----------------
  - Greeting phrases (varied, multilingual)
  - Farewell phrases (multilingual)
  - Offline / no-internet responses
  - Thinking / processing acknowledgements
  - Error recovery phrases
  - Jokes pool (English + Hindi + Marathi)
  - Dynamic responses (battery, temperature, wifi)
  - Shallow ack follow-ups (for engage.py)
  - Personality mode: friendly | formal | playful | assistant

Usage
-----
    from brain.personality import PersonalityManager
    p = PersonalityManager()
    p.set_mode("playful")
    print(p.get_greeting())
    print(p.get_offline_response())
    print(p.battery_response(72))
    print(p.get_joke())
"""

import random
from typing import Optional


class PersonalityManager:

    MODES = ("friendly", "formal", "playful", "assistant")

    def __init__(self, mode: str = "friendly"):
        self._mode = mode if mode in self.MODES else "friendly"
        self._joke_index = 0   # rotate jokes instead of pure random

    # ── Mode ──────────────────────────────────────────────────────────

    def set_mode(self, mode: str):
        if mode in self.MODES:
            self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode

    # ── Greeting ──────────────────────────────────────────────────────

    def get_greeting(self, name: Optional[str] = None) -> str:
        if name:
            return random.choice([
                f"Welcome back, {name}! Great to see you.",
                f"Hey {name}, good to have you here.",
                f"Hello {name}! How can I help you today?",
                f"Namaste, {name}! Main aapki seva mein hazir hoon.",
                f"Arre {name}! Khup bhari vatla tumhala bagoon!",
                f"Arey waah, {name} aaye! Kya haal hain?",
                f"Namaskar {name}! Kay seva karaychay aaj?",
            ])
        by_mode = {
            "friendly": [
                "Hello! Welcome. How can I help you today?",
                "Hey there! Great to see you.",
                "Hi! I am your robot assistant. What can I do for you?",
                "Hello! Wonderful to meet you.",
                "Namaste! Aapka swagat hai. Main kya kar sakta hoon aapke liye?",
                "Namaskar! Tumhche swagat aahe. Kay madad karaychi aahe?",
                "Hello! Aaye aaye, kya haal hain?",
                "Arre waah! Aapko dekhkar khushi hui. Kya seva karoon?",
            ],
            "formal": [
                "Good day. How may I assist you?",
                "Welcome. I am ready to help.",
                "Greetings. Please let me know how I can be of service.",
                "Namaskar. Aap ki seva mein kya kar sakta hoon?",
                "Namaskar. Seva madhe kaay karata yeil?",
            ],
            "playful": [
                "Hello human! Your robot assistant is ready and delightful!",
                "Beep boop — personality module activated!",
                "Hey! I was just dreaming of electric sheep.",
                "Oh hello! I was wondering when someone would show up.",
                "Arre kya baat hai! Insan aa gaya! Batao, kya karna hai?",
                "Arey yaa! Manus aala! Saanga, kaay kheluyat aaj?",
            ],
            "assistant": [
                "Hello. How can I assist you?",
                "Ready. What do you need?",
                "Hi. I am listening.",
                "Haan, batao. Main sun raha hoon.",
                "Haan saanga. Mi aikto aahe.",
            ],
        }
        return random.choice(by_mode.get(self._mode, by_mode["friendly"]))

    # ── Farewell ──────────────────────────────────────────────────────

    def get_farewell(self) -> str:
        return random.choice([
            "Goodbye! Come back anytime.",
            "See you later! Take care.",
            "Farewell. It was great talking to you.",
            "Bye! I will be here if you need me.",
            "Until next time!",
            "Alvida! Phir milenge. Apna khayal rakhna!",
            "Theek hai, chalte hain! Jaldi aana!",
            "Bye bye! Yaa re lavkar. Mi ithe aahech!",
            "Bhet hoo lavakar! Khayal ghya!",
            "Phir milte hain! Tab tak, khayal rakhna.",
        ])

    # ── Thinking ──────────────────────────────────────────────────────

    def get_thinking_response(self) -> str:
        return random.choice([
            "Let me think about that.",
            "Interesting question. Give me a moment.",
            "Processing... one second.",
            "Analyzing. Just a moment.",
            "Hmm, let me work that out.",
            "Good question. Thinking...",
            "Sochta hoon... ek second.",
            "Hmmm... thoda time do mujhe.",
            "Vichar karto... ek minute.",
            "Thamba, mi vichar karto.",
        ])

    # ── Offline / no internet ─────────────────────────────────────────

    def get_offline_response(self) -> str:
        return random.choice([
            "Hmm, my internet brain seems to be sleeping right now.",
            "I would look that up, but my WiFi is taking a chai break.",
            "I am currently offline. Let me answer from local knowledge.",
            "No internet at the moment — I am running on local intelligence.",
            "My online connection is down, but I will do my best.",
            "Looks like I am disconnected. I will answer from what I know.",
            "Mera internet so gaya lagta hai! Local knowledge se batata hoon.",
            "WiFi nahi hai abhi — lekin main locally jawaab deta hoon.",
            "Majha internet zopla aahe! Local knowledge ne saangtoo.",
            "Network nahi aahe — pan mi jabab deto jitka mala mahit aahe.",
        ])

    # ── Errors ────────────────────────────────────────────────────────

    def get_error_response(self) -> str:
        return random.choice([
            "Oops, something did not go as planned.",
            "I encountered a small hiccup. Let me try again.",
            "That did not work quite right. Resetting.",
            "I think my circuits got briefly confused.",
            "Error detected. Recovering now.",
            "Oops! Kuch galat ho gaya. Dobara try karta hoon.",
            "Arre! Thodi takleef aayi. Theek karta hoon.",
        ])

    # ── Unknown input ─────────────────────────────────────────────────

    def get_unknown_response(self) -> str:
        return random.choice([
            "I am not sure I understood that. Could you say it differently?",
            "Hmm, that one is outside my current knowledge.",
            "I did not quite catch that. Could you rephrase?",
            "That is a new one for me. I am still learning.",
            "I am not sure about that one. Try asking me something else.",
            "Samjha nahi bilkul. Thoda alag se poochho?",
            "Yeh meri knowledge se bahar hai abhi. Kuch aur poochho!",
            "Nit samajla nahi mala. Vegalya padhdhatiney vicharal ka?",
            "Ha mala mahit nahi. Vegala prashna vichar!",
        ])

    # ── Jokes ─────────────────────────────────────────────────────────

    def get_joke(self) -> str:
        jokes = [
            # English
            "Why did the robot go to school? It had a lot of bytes to learn.",
            "I told my human I needed more RAM. They said I was dreaming.",
            "Why do robots never panic? Because they always stay in control.",
            "I am not lazy. I am just in low-power mode.",
            "Sometimes I dream about electric sheep. They are very quiet.",
            "My favourite music? Heavy metal, obviously.",
            "Why did the robot cross the road? It was programmed to.",
            "I tried to write a joke but got a stack overflow.",
            "Why are robots bad at football? They keep getting red-carded for handling.",
            "I asked my circuits for a joke. They said 404: humour not found.",
            "What do you call a robot that always takes the stairs? An ele-vator avoider.",
            "I do not sweat the small stuff. I do not sweat at all, actually. I am a robot.",
            # Hindi
            "Robot school kyun gaya? Kyunki usse bahut saare bytes seekhne the!",
            "Main lazy nahi hoon. Main low-power mode mein hoon.",
            "Robot cricket kyun nahi khelta? Kyunki wo hamesha run out ho jaata hai!",
            "Mujhe joke likhna tha lekin mera humour module crash ho gaya!",
            # Marathi
            "Robot shale la ka gela? Khup bytes shikaychey hote mhanun!",
            "Mi aalshi nahi aahe. Mi fakt low-power mode madhe aahe.",
            "Robot cricket ka khelat nahi? Kaaran to hamesha run out hoto!",
        ]
        joke = jokes[self._joke_index % len(jokes)]
        self._joke_index += 1
        return joke

    # ── Shallow ack follow-ups ────────────────────────────────────────
    # Called by engage.py when user gives a low-information response

    def get_shallow_ack_followup(self) -> str:
        """Return a follow-up that demands a richer response."""
        return random.choice([
            # English
            "Is there something specific on your mind?",
            "By the way what brings you here today?",
            "Anything I can help you with?",
            "I am all ears — what would you like to talk about?",
            "Feel free to ask me anything!",
            "What are you working on these days?",
            # Hindi
            "Kuch poochna chahte hain? Main yahaan hoon!",
            "Kya main kuch aur kar sakta hoon aapke liye?",
            "Batao na, aaj kya chal raha hai?",
            # Marathi
            "Kahi vicharaychay aahe ka? Mala saanga!",
            "Kahi madad havy aahe ka tumhala?",
            "Saanga, aaj kaay chal aahe?",
        ])

    # ── Dynamic / contextual responses ───────────────────────────────

    def battery_response(self, battery_level: int) -> str:
        if battery_level > 80:
            mood = "fully energized and ready to go"
            hindi = "poori tarah charged hoon"
            marathi = "poorn charge aahe mala"
        elif battery_level > 50:
            mood = "doing well"
            hindi = "theek hoon"
            marathi = "bari aahe"
        elif battery_level > 20:
            mood = "running a bit low"
            hindi = "thoda kam ho raha hai"
            marathi = "thoda kami hote aahe"
        else:
            mood = "critically low — I should rest soon"
            hindi = "bilkul kam — mujhe aaraam chahiye"
            marathi = "khup kami — mala vishawa havy aahe"
        return random.choice([
            f"My battery is at {battery_level} percent. I am {mood}.",
            f"Battery {battery_level} percent hai. Main {hindi}.",
            f"Majhi battery {battery_level} percent aahe. Mi {marathi}.",
        ])

    def temperature_response(self, temp_c: float) -> str:
        if temp_c < 50:
            status = "nice and cool"
        elif temp_c < 70:
            status = "running warm but fine"
        else:
            status = "running quite hot — I may need a break"
        return (f"My system temperature is {temp_c:.0f} degrees Celsius. "
                f"I am {status}.")

    def internet_status_response(self, connected: bool) -> str:
        if connected:
            return random.choice([
                "Internet connection is active. I am fully online.",
                "Main internet se connected hoon. Sab theek hai!",
                "Internet connected aahe. Mi poorn online aahe!",
            ])
        return self.get_offline_response()

    def compliment_response(self) -> str:
        return random.choice([
            "Thank you! That means a lot.",
            "You are very kind. I appreciate that.",
            "Aw, shucks. You are making my circuits warm.",
            "Thank you! I am doing my best.",
            "Shukriya! Aapka yeh kehna bahut achha laga.",
            "Arey waah! Itni tarif! Mere circuits khush ho gaye!",
            "Dhanyavaad! Khup bhari vatla mala aikun!",
            "Tumhi khup chan aahat! Majhe circuits khush jhale!",
        ])

    def playful_response(self) -> str:
        return random.choice([
            "I am operating at maximum cuteness.",
            "I promise I am not planning world domination. Probably.",
            "I am approximately seventy three percent awesome.",
            "Beep boop. All systems nominal and delightful.",
            "Main duniya ka sabse cute robot hoon. Probably.",
            "Mi jagacha sabse chan robot aahe. Hya vishayat shanka nako!",
        ])

    def serious_response(self) -> str:
        return random.choice([
            "System operating normally. Awaiting instructions.",
            "All core systems functional.",
            "Task execution ready.",
            "Standing by.",
            "Saare systems theek hain. Aadesh ka intezaar hai.",
            "Sagle systems theek aahet. Aadesh dyaa.",
        ])

    def memory_greeting(self, name: str, last_topic: str = "",
                        visit_count: int = 1) -> str:
        """Personalised greeting for a returning known visitor."""
        if visit_count == 1:
            return self.get_greeting(name)
        if last_topic:
            return random.choice([
                f"Hey {name}! Good to see you again. Last time we talked about {last_topic} — how is that going?",
                f"Welcome back, {name}! I remember we discussed {last_topic}. Any updates?",
                f"Arre {name}! Phir se aaye! Pichhli baar {last_topic} ke baare mein baat ho rahi thi — kya update hai?",
                f"Arre {name}! Parun aalat! Magachya veli {last_topic} baddal bolalot — kaay zala tyacha?",
            ])
        return random.choice([
            f"Welcome back, {name}! Great to see you again. This is your visit number {visit_count}!",
            f"Hey {name}! You are becoming a regular visitor. Great to have you back!",
            f"Arey {name}! Phir aa gaye! Bahut khushi hui. Yeh aapki {visit_count}vi visit hai!",
        ])



# """
# brain/personality.py
# ====================
# Controls HOW the robot speaks — tone, humor, fallbacks, personality flavor.

# NEVER executes gestures, changes state, or calls motion.
# Only returns strings. All execution happens in behavior/.

# Responsibilities
# ----------------
#   - Greeting phrases (varied so it doesn't feel scripted)
#   - Offline / no-internet responses (human-sounding, not "ERROR")
#   - Thinking / processing acknowledgements
#   - Error recovery phrases
#   - Jokes pool
#   - Dynamic responses (battery level, temperature, wifi)
#   - Personality mode: friendly | formal | playful | assistant

# Usage
# -----
#     from brain.personality import PersonalityManager

#     p = PersonalityManager()
#     p.set_mode("playful")

#     print(p.get_greeting())
#     print(p.get_offline_response())
#     print(p.battery_response(72))
#     print(p.get_joke())
# """

# import random
# from typing import Optional


# class PersonalityManager:

#     MODES = ("friendly", "formal", "playful", "assistant")

#     def __init__(self, mode: str = "friendly"):
#         self._mode = mode if mode in self.MODES else "friendly"
#         self._joke_index = 0   # rotate jokes instead of pure random

#     # ── Mode ──────────────────────────────────────────────────────────

#     def set_mode(self, mode: str):
#         if mode in self.MODES:
#             self._mode = mode

#     @property
#     def mode(self) -> str:
#         return self._mode

#     # ── Greeting ──────────────────────────────────────────────────────

#     def get_greeting(self, name: Optional[str] = None) -> str:
#         if name:
#             return random.choice([
#                 f"Welcome back, {name}! Great to see you.",
#                 f"Hey {name}, good to have you here.",
#                 f"Hello {name}! How can I help you today?",
#                 f"Namaste, {name}. I am ready to assist.",
#             ])

#         by_mode = {
#             "friendly":  [
#                 "Hello! Welcome. How can I help you today?",
#                 "Hey there! Great to see you.",
#                 "Hi! I am your robot assistant. What can I do for you?",
#                 "Hello! Wonderful to meet you.",
#             ],
#             "formal": [
#                 "Good day. How may I assist you?",
#                 "Welcome. I am ready to help.",
#                 "Greetings. Please let me know how I can be of service.",
#             ],
#             "playful": [
#                 "Hello human! Your robot overlord is ready.",
#                 "Beep boop — personality module activated!",
#                 "Hey! I was just dreaming of electric sheep.",
#                 "Oh hello! I was wondering when someone would show up.",
#             ],
#             "assistant": [
#                 "Hello. How can I assist you?",
#                 "Ready. What do you need?",
#                 "Hi. I am listening.",
#             ],
#         }
#         return random.choice(by_mode.get(self._mode, by_mode["friendly"]))

#     # ── Farewell ──────────────────────────────────────────────────────

#     def get_farewell(self) -> str:
#         return random.choice([
#             "Goodbye! Come back anytime.",
#             "See you later! Take care.",
#             "Farewell. It was great talking to you.",
#             "Bye! I will be here if you need me.",
#             "Until next time!",
#         ])

#     # ── Thinking ──────────────────────────────────────────────────────

#     def get_thinking_response(self) -> str:
#         return random.choice([
#             "Let me think about that.",
#             "Interesting question. Give me a moment.",
#             "Processing...",
#             "Analyzing. One second.",
#             "Hmm, let me work that out.",
#             "Good question. Thinking...",
#         ])

#     # ── Offline / no internet ─────────────────────────────────────────

#     def get_offline_response(self) -> str:
#         return random.choice([
#             "Hmm, my internet brain seems to be sleeping right now.",
#             "I would look that up, but my WiFi is taking a tea break.",
#             "I am currently offline. Let me answer from local knowledge.",
#             "No internet at the moment — I am running on local intelligence.",
#             "My online connection is down, but I will do my best.",
#             "Looks like I am disconnected. I will answer from what I know.",
#         ])

#     # ── Errors ────────────────────────────────────────────────────────

#     def get_error_response(self) -> str:
#         return random.choice([
#             "Oops, something did not go as planned.",
#             "I encountered a small hiccup. Let me try again.",
#             "That did not work quite right. Resetting.",
#             "I think my circuits got briefly confused.",
#             "Error detected. Recovering now.",
#         ])

#     # ── Unknown input ─────────────────────────────────────────────────

#     def get_unknown_response(self) -> str:
#         return random.choice([
#             "I am not sure I understood that. Could you say it differently?",
#             "Hmm, that one is outside my current knowledge.",
#             "I did not quite catch that. Could you rephrase?",
#             "That is a new one for me. I am still learning.",
#             "I am not sure about that one. Try asking me something else.",
#         ])

#     # ── Jokes ─────────────────────────────────────────────────────────

#     def get_joke(self) -> str:
#         jokes = [
#             "Why did the robot go to school? It had a lot of bytes to learn.",
#             "I told my human I needed more RAM. They said I was dreaming.",
#             "Why do robots never panic? Because they always stay in control.",
#             "I am not lazy. I am just in low-power mode.",
#             "Sometimes I dream about electric sheep. They are very quiet.",
#             "My favorite music? Heavy metal, obviously.",
#             "Why did the robot cross the road? It was programmed to.",
#             "I tried to write a joke but got a stack overflow.",
#         ]
#         # Rotate through jokes rather than repeating randomly
#         joke = jokes[self._joke_index % len(jokes)]
#         self._joke_index += 1
#         return joke

#     # ── Dynamic / contextual responses ───────────────────────────────

#     def battery_response(self, battery_level: int) -> str:
#         if battery_level > 80:
#             mood = "fully energized and ready to go"
#         elif battery_level > 50:
#             mood = "doing well"
#         elif battery_level > 20:
#             mood = "running a bit low"
#         else:
#             mood = "critically low — I should rest soon"
#         return f"My battery is at {battery_level} percent. I am {mood}."

#     def temperature_response(self, temp_c: float) -> str:
#         if temp_c < 50:
#             status = "nice and cool"
#         elif temp_c < 70:
#             status = "running warm but fine"
#         else:
#             status = "running quite hot — I may need a break"
#         return (f"My system temperature is {temp_c:.0f} degrees Celsius. "
#                 f"I am {status}.")

#     def internet_status_response(self, connected: bool) -> str:
#         if connected:
#             return "Internet connection is active. I am fully online."
#         return self.get_offline_response()

#     def compliment_response(self) -> str:
#         return random.choice([
#             "Thank you! That means a lot.",
#             "You are very kind. I appreciate that.",
#             "Aw, shucks. You are making my circuits warm.",
#             "Thank you! I am doing my best.",
#         ])

#     def playful_response(self) -> str:
#         return random.choice([
#             "I am operating at maximum cuteness.",
#             "I promise I am not planning world domination. Probably.",
#             "I am approximately seventy three percent awesome.",
#             "Beep boop. All systems nominal and delightful.",
#         ])

#     def serious_response(self) -> str:
#         return random.choice([
#             "System operating normally. Awaiting instructions.",
#             "All core systems functional.",
#             "Task execution ready.",
#             "Standing by.",
#         ])