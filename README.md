# Dynamic Tactical AI · Coach Lab (showcase)

**Test a coach's idea on a real moment before trying it on the pitch.**

We take a real attack from tracking data and change one thing the coach asks for (move a player, swap a player, or give a team instruction). Then we replay it many times in a football simulator, once with the change and once without.

This repository only shows the project: videos, pictures and a summary. The source code is in a private repository and is available on request.

![Coach Lab board](images/coach_lab_board.jpg)

---

## How it works

| Step | What happens |
|---|---|
| 1 · Real moment | Real tracking data of all 22 players and the ball |
| 2 · Player models | How each player usually moves and plays, learned from his matches |
| 3 · Coach's change | Move a player, swap him for another player, or give a team instruction |
| 4 · Replay in GRF | Google Research Football plays the same attack with the same luck (same random seeds), with and without the change |
| 5 · Result | Threat, xG and goals, with a 95% interval: up, down, or noise |

Paired replays matter: the only difference between the two versions is the coach's instruction.

---

## Data sets

| Data | What |
|---|---|
| **DFL open data** | 7 German matches, full tracking of all 22 players and the ball |
| **PFF FC World Cup 2022** | 64 matches, tracking (national teams) |
| **StatsBomb 360** | Leverkusen 23/24, Euro 2020/24, World Cup 2022: events and freeze frames |
| **Wyscout** | 5 European leagues 2017/18: events |

## Models

| Model | What it does |
|---|---|
| **Movement GNN + GRU** | Where every player moves next (shared by all players) |
| **Role and player corrections** | Small ridge layers: first the typical player in that role, then the player himself |
| **On-ball choice (Bayesian)** | Shot, dribble, carry or pass, with a 90% range |
| **Team decisions** | Who gets the pass, and when to shoot |
| **Threat and xG** | How dangerous a moment is, and how good a shot is |
| **GRF simulator** | Google Research Football plays the replays |

Each player is a stack of weights: shared, then role, then a small personal correction. The models are trained once, and the Coach Lab only runs them (inference, no retraining).

---

## Demo result: the coach moves Klaus (#11, right midfield)

Fortuna Düsseldorf v SSV Jahn Regensburg, 27:01. Each instruction was tested on 10 paired replays; ± is the 95% interval.

| Coach's instruction | Threat (0 to 1) | Verdict | What we see |
|---|---|---|---|
| Run forward | 0.21 → 0.31 ± 0.13 | noise | He never gets the ball |
| Come inside | 0.21 → 0.41 ± 0.18 | clear gain | Gets the ball in 4 of 10 |
| Stay wide | 0.21 → 0.32 ± 0.10 | small gain | 2 of 10 replays score |
| Drop back | 0.21 → 0.21 | no change | Safe, adds nothing |
| **Diagonal to the box** | **0.21 → 0.41 ± 0.14** | **best** | Gets the ball in 7 of 10, shots 0.9 → 2.6 |

![Coach Lab result](images/coach_lab_result.jpg)

## Checked on 60 new replays

| Moment | With vs without | Threat change |
|---|---|---|
| 41:50 · Klaus 5 m wider | goals 10 → 19 | +0.11 ± 0.06 |
| 27:01 · Hendrix + Kownacki + full-back overlap | goals 3 → 14 | +0.25 ± 0.06 |
| All 8 real moments | 51 goals with the suggested play vs 28 without (480 replays each) | gain in 6 of 8 |

When you test many ideas, one can look good by luck. That is why the best ideas are re-tested on replays they have never seen.

---

## New: "Any moment" (move or swap)

- Play the full match, pause at any frame and pick player A.
- **Move:** drag A to a new spot, and his own model plays on.
- **Swap:** replace A with player B (for example, from the World Cup 2022 data), and B's weights play in A's place.
- **Hybrid rule for everyone else:** each other player follows his real path until the changed player or the ball comes within 10 m. After that, his own model takes over. This halves the drift from reality (6.7 m vs 13.1 m after 10 s).
- Choose a window of 10, 20 or 30 s and 4 to 24 paired replays.

---

## Videos

| Video | What it shows |
|---|---|
| [Short best-move clip](videos/klaus_best_move.mp4) (1 min) | The coach drags Klaus diagonally to the box; result 0.21 → 0.41 |
| [Klaus player demo](videos/klaus_player_demo.mp4) | Klaus's player card, the five instructions, the best move, and the 3D view |
| [Coach Lab 10-step demo](videos/coach_lab_demo.mp4) | A tour of the 2D tactics board in 10 steps |
| [Proposal video (English)](videos/Tactics_AI_Proposal_Video_v3_EN.mp4) | The project proposal |
| [Proposal video (French)](videos/Tactics_AI_Proposal_Video_v3_FR.mp4) | The same proposal in French |

To watch a video, click its link and then use GitHub's "View raw" or download button.

---

## Limits

- GRF is a simulator, not the real match. Results tell you which ideas are worth trying, not what will happen.
- Personal corrections are small, because most players have only a few matches of tracking data.
- Ideas are screened on 10 replays, and only the ones that hold up on 60 new replays are kept.

## Contact

The code and the models are in a private repository. Please ask the author for access.
