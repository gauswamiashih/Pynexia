# Project 2: Simple Rule-Based Chatbot

## Problem Statement
Build an interactive terminal chatbot using classical rule-based AI techniques without external NLP or ML libraries.

## Approach & Algorithm
- **Text Normalization:** Input is converted to lowercase, stripped of punctuation (`string.punctuation`), and normalized to single spaces via `re.sub`.
- **Intent Matching:** Ordered rules map intent categories (`exit`, `greeting`, `help`, `time_date`, `internship_info`, `identity`, `how_are_you`, `thanks`) to compiled regular expressions (`re.compile`).
- **Fallback & Loop:** Unrecognized inputs return a helpful fallback prompt, and the terminal loop runs cleanly until an exit command or interrupt is received.

## How to Run

```bash
cd 02-rule-based-chatbot
python chatbot.py
```

## Sample Output

```text
==========================================
      Simple Rule-Based AI Chatbot        
==========================================
Type 'help' for topics or 'quit'/'bye' to exit.

You: Hello!
Bot: Hello! I am your Week 1 AI Assistant. Type 'help' to see what I can talk about.

You: What is Week 1 about?
Bot: Week 1 covers Classical AI Foundations, State-Space Search & Problem Solving:
  1. Water Jug Problem (BFS state-space search)
  2. Rule-Based Chatbot (text cleaning & pattern matching)
  3. Tic-Tac-Toe AI (Minimax game tree search)
  4. Maze Solver (A* search with Manhattan heuristic)

You: What time is it?
Bot: The current local date and time is Friday, 27 November 2026 08:31 AM.

You: random gibberish
Bot: I'm not sure I understand that yet. Try asking about 'internship', 'time', or type 'help'.

You: bye
Bot: Goodbye! Best of luck with your Week 1 AI Foundations projects.
```

## Demo Preview

![Rule-Based Chatbot Demo](./demo.png)
