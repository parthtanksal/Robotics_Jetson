"""
brain/engage.py
===============
Conversation engagement driver for the V2 Premium Robot.

Fixes vs previous version
--------------------------
  - Rich response now boosts score by +2 (was +1).
    Reason: after one shallow ack (score 5→4), a rich response
    must cross back above 5. With +1 it only reached 5 (not > 5).
    With +2 it reaches 6, correctly signalling re-engagement.
  - Shallow ack streak resets correctly after topic injection.

Responsibilities
----------------
  1. Shallow acknowledgement detection
  2. Topic injection from local_knowledge.json
  3. Silence escalation: nudge (8s) → topic (15s) → exit (30s)
  4. Engagement score 0–10
  5. Person memory: load/save via local_knowledge.json
"""

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Optional, List

from utils.logger import get_logger
import config

log = get_logger(__name__)

_KNOWLEDGE_FILE = config.KNOWLEDGE_FILE

_SHALLOW_ACK_STREAK_LIMIT = 2

_SILENCE_NUDGE_SEC  =  8.0
_SILENCE_TOPIC_SEC  = 15.0
_SILENCE_EXIT_SEC   = 60.0

_SCORE_MIN  =  0
_SCORE_MAX  = 10
_SCORE_INIT =  5

_RICH_BOOST    = 2   # score boost on a rich (non-shallow) response
_SHALLOW_DECAY = 1   # score decay on a shallow ack


@dataclass
class EngageResult:
    should_follow_up:    bool = False
    follow_up_text:      str  = ""
    should_inject_topic: bool = False
    topic_text:          str  = ""
    engagement_score:    int  = _SCORE_INIT
    is_shallow:          bool = False


@dataclass
class SilenceAction:
    gesture:       Optional[str] = None
    speak:         Optional[str] = None
    exit_interact: bool          = False


class EngageManager:
    """
    Manages engagement quality during INTERACT state.

    Parameters
    ----------
    knowledge_file : str
        Path to local_knowledge.json
    """

    def __init__(self, knowledge_file: str = _KNOWLEDGE_FILE):
        self._knowledge_file = knowledge_file
        self._knowledge      = self._load_knowledge()

        self._engagement_score:   int   = _SCORE_INIT
        self._shallow_streak:     int   = 0
        self._session_topics_used: List[str] = []

        self._last_speech_time:        float = time.monotonic()
        self._silence_nudged:          bool  = False
        self._silence_topic_injected:  bool  = False

        self._current_person: Optional[str] = None

        log.info("[EngageManager] initialised")

    # ── Public API ────────────────────────────────────────────────────

    def set_person(self, name: Optional[str]) -> None:
        self._current_person = name

    def reset_session(self) -> None:
        self._engagement_score        = _SCORE_INIT
        self._shallow_streak          = 0
        self._silence_nudged          = False
        self._silence_topic_injected  = False
        self._last_speech_time        = time.monotonic()

    def on_user_spoke(self) -> None:
        self._last_speech_time       = time.monotonic()
        self._silence_nudged         = False
        self._silence_topic_injected = False

    def process(self, text: str, intent: str,
                person_name: Optional[str] = None) -> EngageResult:
        """
        Process one user utterance and return engagement actions.
        """
        self.on_user_spoke()
        is_shallow = self._is_shallow(text, intent)
        result     = EngageResult(is_shallow=is_shallow)

        if is_shallow:
            self._shallow_streak  += 1
            self._engagement_score = max(_SCORE_MIN,
                                         self._engagement_score - _SHALLOW_DECAY)
            log.debug(f"[Engage] shallow streak={self._shallow_streak} "
                      f"score={self._engagement_score}")

            if self._shallow_streak >= _SHALLOW_ACK_STREAK_LIMIT:
                topic = self._pick_topic()
                if topic:
                    result.should_inject_topic = True
                    result.topic_text          = topic["text"]
                    log.info(f"[Engage] topic injected: {topic['id']!r}")
                else:
                    result.should_follow_up = True
                    result.follow_up_text   = self._pick_follow_up()
                self._shallow_streak = 0
            else:
                result.should_follow_up = True
                result.follow_up_text   = self._pick_follow_up()

        else:
            # Rich response — reset streak, boost score by _RICH_BOOST
            self._shallow_streak   = 0
            self._engagement_score = min(_SCORE_MAX,
                                         self._engagement_score + _RICH_BOOST)
            log.debug(f"[Engage] rich response — score={self._engagement_score}")

            if person_name and intent not in (
                "greeting", "farewell", "shallow_ack", "unknown"
            ):
                self._update_person_topic(person_name, text, intent)

        result.engagement_score = self._engagement_score
        return result

    def on_silence_tick(self) -> SilenceAction:
        silence = time.monotonic() - self._last_speech_time
        action  = SilenceAction()

        if silence >= _SILENCE_EXIT_SEC:
            action.exit_interact = True
            log.info(f"[Engage] silence {silence:.0f}s → exit INTERACT")

        elif silence >= _SILENCE_TOPIC_SEC and not self._silence_topic_injected:
            topic = self._pick_topic()
            action.speak = topic["text"] if topic else self._pick_follow_up()
            self._silence_topic_injected = True
            log.info(f"[Engage] silence topic at {silence:.0f}s")

        elif silence >= _SILENCE_NUDGE_SEC and not self._silence_nudged:
            action.speak   = self._nudge_phrase()
            action.gesture = "thinking"
            self._silence_nudged = True
            log.info(f"[Engage] silence nudge at {silence:.0f}s")

        return action

    @property
    def engagement_score(self) -> int:
        return self._engagement_score

    @property
    def is_highly_engaged(self) -> bool:
        return self._engagement_score >= 7

    @property
    def is_disengaged(self) -> bool:
        return self._engagement_score <= 3

    # ── Person memory ─────────────────────────────────────────────────

    def load_person_memory(self, name: str) -> dict:
        persons = self._knowledge.get("persons", {})
        return persons.get(name, {
            "last_seen":          "",
            "visit_count":        0,
            "last_topic":         "",
            "interests":          [],
            "preferred_language": "english",
            "notes":              "",
        })

    def save_person_memory(self, name: str, memory: dict) -> None:
        if "persons" not in self._knowledge:
            self._knowledge["persons"] = {}
        self._knowledge["persons"][name] = memory
        self._save_knowledge()

    def record_visit(self, name: str) -> dict:
        import datetime
        memory = self.load_person_memory(name)
        memory["visit_count"] = memory.get("visit_count", 0) + 1
        memory["last_seen"]   = datetime.datetime.now().isoformat()
        self.save_person_memory(name, memory)
        return memory

    # ── Internal ─────────────────────────────────────────────────────

    def _is_shallow(self, text: str, intent: str) -> bool:
        if intent == "shallow_ack":
            return True
        normalized    = text.strip().lower()
        shallow_words = self._knowledge.get("shallow_ack_keywords", [])
        if normalized in shallow_words:
            return True
        # Single-word non-command responses
        if (len(normalized.split()) == 1 and
                intent not in ("gesture_wave", "gesture_namaskar",
                               "gesture_explain", "time_query", "date_query")):
            return True
        return False

    def _pick_topic(self) -> Optional[dict]:
        topics = self._knowledge.get("topic_starters", [])
        unused = [t for t in topics
                  if t.get("id") not in self._session_topics_used]
        if not unused:
            self._session_topics_used = []
            unused = topics
        if not unused:
            return None
        topic = random.choice(unused)
        self._session_topics_used.append(topic["id"])
        return topic

    def _pick_follow_up(self) -> str:
        fq  = self._knowledge.get("follow_up_questions", {})
        all_q: List[str] = []
        for qs in fq.values():
            all_q.extend(qs)
        return random.choice(all_q) if all_q else "Is there something I can help you with?"

    def _nudge_phrase(self) -> str:
        return random.choice([
            "Still there? Take your time.",
            "No rush — I am right here.",
            "Feel free to ask me anything!",
            "Main yahaan hoon! Kuch poochna hai?",
            "Thamba, mi ithe aahech. Vicharaycha aahe ka kahi?",
        ])

    def _update_person_topic(self, name: str, text: str, intent: str) -> None:
        memory = self.load_person_memory(name)
        memory["last_topic"] = intent.replace("_", " ")
        self.save_person_memory(name, memory)

    def _load_knowledge(self) -> dict:
        try:
            with open(self._knowledge_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            log.info(f"[Engage] knowledge loaded from {self._knowledge_file}")
            return data
        except FileNotFoundError:
            log.warning(f"[Engage] knowledge file not found — using empty")
            return {}
        except json.JSONDecodeError as e:
            log.error(f"[Engage] JSON parse error: {e}")
            return {}

    def _save_knowledge(self) -> None:
        try:
            tmp = self._knowledge_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._knowledge, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self._knowledge_file)
        except Exception as e:
            log.error(f"[Engage] save failed: {e}")