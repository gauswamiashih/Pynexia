# Project 3: Tic-Tac-Toe AI (Minimax)

## Problem Statement
Create a terminal-based Tic-Tac-Toe game where a human player competes against an unbeatable computer opponent.

## Approach & Algorithm
- **Board Representation:** A 9-element list represents the 3x3 grid (displayed to the user as positions `1` through `9`).
- **Move Validation & End States:** Inputs are validated for range (`1-9`) and availability, and all 8 winning lines plus board-full draw conditions are checked after every move.
- **Minimax Search:** The AI evaluates every legal game tree branch recursively. Terminal scores are depth-adjusted (`10 - depth` for AI win, `depth - 10` for human win, `0` for draw) so the AI wins as fast as possible and never loses.

## How to Run

```bash
cd 03-tic-tac-toe-ai
python tic_tac_toe.py
```

## Sample Output

```text
==========================================
        Tic-Tac-Toe AI (Minimax)          
==========================================
Play as X (first) or O (second)? [X/o]: X

You are 'X'. Computer is 'O'.
Position guide:
 1 | 2 | 3 
---+---+---
 4 | 5 | 6 
---+---+---
 7 | 8 | 9 


   |   |   
---+---+---
   |   |   
---+---+---
   |   |   

Enter your move (1-9): 5

   |   |   
---+---+---
   | X |   
---+---+---
   |   |   

Computer is thinking...
Computer placed 'O' at position 1.

 O |   |   
---+---+---
   | X |   
---+---+---
   |   |   
...
Result: Computer wins!

Play again? (y/n): n
Thanks for playing!
```

## Demo Preview

![Tic-Tac-Toe AI Demo](./demo.png)
