"""
Simple Rule-Based Chatbot using Text Normalization and Regex Pattern Matching.

Demonstrates classical pattern-matching AI:
1. Normalize raw user input (lowercase, strip punctuation, collapse spaces).
2. Match normalized text against ordered intent rules using regular expressions.
3. Return an appropriate response and maintain a clean terminal chat loop.
"""

from datetime import datetime
import re
import string
from typing import Callable, List, Tuple

# Each rule maps an intent name to (compiled_regex_patterns, response_generator)
Rule = Tuple[str, List[re.Pattern[str]], Callable[[], str]]


def normalize_text(text: str) -> str:
    """Lowercase text, remove punctuation, and collapse extra whitespace."""
    lowered = text.lower().strip()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", no_punct).strip()


def build_rules() -> List[Rule]:
    """Create ordered intent-matching rules using compiled regex patterns."""
    rules: List[Rule] = [
        (
            "exit",
            [re.compile(r"\b(bye|goodbye|exit|quit|see you|cya)\b")],
            lambda: "Goodbye! Best of luck with your Week 1 AI Foundations projects.",
        ),
        (
            "greeting",
            [re.compile(r"\b(hi|hello|hey|good morning|good afternoon|good evening|namaste)\b")],
            lambda: "Hello! I am your Week 1 AI Assistant. Type 'help' to see what I can talk about.",
        ),
        (
            "help",
            [re.compile(r"\b(help|commands|options|what can you do|menu)\b")],
            lambda: (
                "I can respond to:\n"
                "  - Greetings (hi, hello, hey)\n"
                "  - Time or date queries (what time is it, today's date)\n"
                "  - Internship & Week 1 info (internship, week 1, projects, topics)\n"
                "  - Small talk (how are you, who are you, thanks)\n"
                "  - Exit commands (bye, exit, quit)"
            ),
        ),
        (
            "time_date",
            [
                re.compile(r"\b(time|clock)\b"),
                re.compile(r"\b(date|day|today)\b"),
            ],
            lambda: f"The current local date and time is {datetime.now().strftime('%A, %d %B %Y %I:%M %p')}.",
        ),
        (
            "internship_info",
            [
                re.compile(r"\b(internship|pynexia|week 1|week1|assignment|assignments|projects?)\b"),
                re.compile(r"\b(ai|artificial intelligence|search|bfs|minimax|astar)\b"),
            ],
            lambda: (
                "Week 1 covers Classical AI Foundations, State-Space Search & Problem Solving:\n"
                "  1. Water Jug Problem (BFS state-space search)\n"
                "  2. Rule-Based Chatbot (text cleaning & pattern matching)\n"
                "  3. Tic-Tac-Toe AI (Minimax game tree search)\n"
                "  4. Maze Solver (A* search with Manhattan heuristic)"
            ),
        ),
        (
            "identity",
            [re.compile(r"\b(who are you|your name|what are you)\b")],
            lambda: "I am a rule-based chatbot built in pure Python using regex pattern matching.",
        ),
        (
            "how_are_you",
            [re.compile(r"\b(how are you|how is it going|how are u)\b")],
            lambda: "I am running smoothly and ready to chat! How is your coding going?",
        ),
        (
            "thanks",
            [re.compile(r"\b(thanks|thank you|thx|appreciate)\b")],
            lambda: "You're welcome! Let me know if you need anything else.",
        ),
    ]
    return rules


def match_intent(cleaned_text: str, rules: List[Rule]) -> Tuple[str, str]:
    """
    Evaluate rules in priority order and return (intent_name, response_text).
    Falls back to a default response when no pattern matches.
    """
    if not cleaned_text:
        return "empty", "It looks like you didn't type anything. Say 'hello' or 'help'!"

    for intent, patterns, response_fn in rules:
        if any(pattern.search(cleaned_text) for pattern in patterns):
            return intent, response_fn()

    return (
        "fallback",
        "I'm not sure I understand that yet. Try asking about 'internship', 'time', or type 'help'.",
    )


def run_chatbot() -> None:
    """Run the interactive terminal conversation loop."""
    rules = build_rules()

    print("==========================================")
    print("      Simple Rule-Based AI Chatbot        ")
    print("==========================================")
    print("Type 'help' for topics or 'quit'/'bye' to exit.\n")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Session ended. Goodbye!")
            break

        cleaned = normalize_text(user_input)
        intent, response = match_intent(cleaned, rules)
        print(f"Bot: {response}\n")

        if intent == "exit":
            break


if __name__ == "__main__":
    run_chatbot()
