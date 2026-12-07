# Dynamic Tactical AI in Football · Coach Lab

### Pause a real match. Move your players. Play it on. See what would have happened.

**Test a coach's idea on a real moment before trying it on the pitch.**

A coach watches a real match, stops it at any second, moves up to three of his players (or swaps one for another player), and presses **Run**. A football simulator then plays the game on from that exact moment for up to **2 minutes**, many times with the change and many times without it, using player models learned from real tracking data. The answer comes back with how sure we can be: **up**, **down**, or **just luck**.

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-GNN%20%2B%20GRU-EE4C2C) ![Simulator](https://img.shields.io/badge/Simulator-Google%20Research%20Football-34A853) ![Data](https://img.shields.io/badge/Data-91%20real%20matches-1f6feb) ![Status](https://img.shields.io/badge/status-research%20prototype-orange)

> This repository is the **public showcase**: the idea, the architecture, results, presentations and demo videos.
> The source code, trained models and data pipelines are in a **private repository**, available on request.

[![Coach pauses the match, moves two players, plays on for 2 minutes](images/thumbs/Demo_11_Coach_Pauses_the_Match_2_Min_What-If.jpg)](videos/Demo_11_Coach_Pauses_the_Match_2_Min_What-If.mp4)

*▶ Start here: the 7-minute narrated demo. The coach pauses the match, moves two players, plays on for 2 minutes and reads the result.*

---

## Contents

1. [The idea in 30 seconds](#the-idea-in-30-seconds)
2. [Architecture](#architecture)
3. [Pipelines](#pipelines)
4. [Data](#data)
5. [Models](#models)
6. [Key results](#key-results)
7. [Demo videos (in order)](#demo-videos-in-order)
8. [Presentations (in order)](#presentations-in-order)
9. [Project timeline](#project-timeline)
10. [Honest limits](#honest-limits)

---

## The idea in 30 seconds

| | |
|---|---|
| **The problem** | A real match happens only once. A coach can never see what *would* have happened if a player had stood somewhere else. |
| **Our answer** | Rebuild the real moment inside a football simulator, let player models trained on real data play it on, and replay it many times with and without the coach's change. |
| **Why it is fair** | Every replay is played twice with the **same luck** (same random seed): once as it was, once with the change. The only difference between the two is the coach's idea. |
| **What the coach gets** | Danger, expected goals, shots and goals after 10 s, 30 s, 1 min and 2 min, each with a 95% range and a plain verdict: up, down, or noise. |

---

## Architecture

![Architecture animation](images/architecture_animation.gif)

```mermaid
flowchart LR
    subgraph L1["① Data"]
        A1[DFL Bundesliga<br/>tracking]
        A2[PFF World Cup 2022<br/>tracking]
        A3[SkillCorner<br/>broadcast tracking]
        A4[StatsBomb · Wyscout<br/>events]
        A5[SoccerNet<br/>TV clips]
    end
    subgraph L2["② Key States"]
        B1[Moments where play<br/>really changed]
    end
    subgraph L3["③ Graphs"]
        C1[22 players + ball<br/>as a network]
    end
    subgraph L4["④ Models"]
        D1[Movement<br/>GNN + GRU]
        D2[Role + personal<br/>corrections]
        D3[On-ball decisions<br/>pass · shot · dribble]
        D4[Threat · xG ·<br/>possession value]
    end
    subgraph L5["⑤ Simulator"]
        E1[Google Research<br/>Football]
    end
    subgraph L6["⑥ Coach Lab"]
        F1[Pause · move · swap<br/>· instruct]
        F2[Paired replays<br/>with vs without]
        F3[Result + trust]
    end
    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    F1 --> E1
    E1 --> F2 --> F3
```

| Layer | What it does | In plain words |
|---|---|---|
| **① Data** | Loads real tracking and event data into one common format (pitch metres, seconds, teams, roles) | Every source speaks the same language |
| **② Key States** | Keeps only the frames where play really moved: `D = 0.4·D_abs + 0.4·D_rel + 0.2·D_ball ≥ 3 m` | Skip the boring frames, keep the moments that matter |
| **③ Graphs** | Turns each Key State into a graph: players and ball are nodes, neighbours are linked (Delaunay or radius) plus a ball-owner pass graph | Football is about relations, not single players |
| **④ Models** | Learn how players move, who gets the pass, when they shoot, and how dangerous a moment is | The "brain" of every player |
| **⑤ Simulator** | Google Research Football plays the moment on, with our models steering all 22 players | A safe place to try ideas |
| **⑥ Coach Lab** | The web pages a coach uses: pause, move, run, compare, trust | Where the coach asks "what if?" |

![Models flowchart](images/models_flowchart.png)

---

## Pipelines

### 1 · Training pipeline (done once, offline)

```mermaid
flowchart LR
    R[Raw tracking<br/>+ events] --> N[Normalise<br/>coords · time · roles]
    N --> K[Key States<br/>+ sequences]
    K --> G[Graphs<br/>Delaunay / radius / pass]
    G --> M[Movement model<br/>GNN + GRU]
    M --> C[Role and player<br/>corrections · ridge]
    G --> O[On-ball model<br/>Bayesian choice]
    G --> V[Threat · xG ·<br/>possession value]
    C & O & V --> W[(Saved weights<br/>per player)]
```

- **Movement model:** one shared network for all players predicts where everyone goes next; a small role layer and a personal layer sit on top. Each player is a stack of weights: *shared → role → himself*.
- **Model v2 (December 2026):** retrained for 2.2 h on the World Cup plus 5 Bundesliga matches, with noise in the inputs so it **recovers from its own small mistakes**. That matters most in long runs.
- **Honest testing:** every number is measured on matches the model **never saw** (leave-one-match-out).

### 2 · Coach pipeline (every time the coach presses Run)

```mermaid
sequenceDiagram
    participant Coach
    participant Page as Coach Lab page
    participant Sim as GRF simulator
    participant Models as Player models
    Coach->>Page: watch real match, pause at 27:01
    Coach->>Page: drag up to 3 players (or swap one)
    Coach->>Page: choose 10 s … 2 min, 4–24 replays
    Page->>Sim: real positions + last 2 s of movement
    loop every replay (same seed twice)
        Sim->>Models: where does each player go?
        Models-->>Sim: moves, passes, shots
        Note over Sim: version A: no change<br/>version B: coach's change
    end
    Sim-->>Page: danger · xG · shots · goals · drift
    Page-->>Coach: difference ± 95% range → up / down / noise
```

- **Hybrid start:** the other players first follow their **real** paths; only when a moved player or the ball comes within 10 m does their model take over. The start stays as real as possible.
- **Drift check:** every run also measures how far the simulated players are from the real ones, second by second, so the coach knows how long the picture stays realistic.

| The coach's board | The result: real match · no change · with the move |
|---|---|
| ![Coach Lab board](images/coach_lab_board.jpg) | ![Coach Lab result](images/coach_lab_result.jpg) |

---

## Data

| Source | What | Size |
|---|---|---|
| **DFL open data** (Bundesliga / 2. Bundesliga) | Optical tracking of all 22 players and the ball, plus events | 7 matches |
| **PFF FC World Cup 2022** | Broadcast tracking and events of national teams | 64 matches |
| **SkillCorner open data** | Broadcast tracking, A-League | 20 matches |
| **StatsBomb 360** | Events and freeze frames (Leverkusen 23/24, Euro 2020/24, World Cup 2022) | Event data |
| **Wyscout** | Events, 5 European leagues 2017/18 | Event data |
| **SoccerNet** | 30-second TV clips with labelled positions (video → positions test) | 49 clips |

**Rule:** real data is the reference. The simulator is judged against reality, never the other way round.

---

## Models

| Model | What it predicts | Trained on |
|---|---|---|
| **Movement GNN + GRU** | Where every player will be at the next Key State | DFL + World Cup tracking |
| **Role and personal corrections** | How a centre-back, a winger… and then this exact player differ from the average | Per role, per player |
| **Ball-owner pass graph** | Who will receive the pass | 3,987 real passes |
| **On-ball choice (Bayesian)** | Shot, dribble, carry or pass, with a 90% range | Events + tracking |
| **Team decisions** | Receiver choice and shooting distance per team | World Cup teams |
| **Threat, xG, possession value** | How dangerous a moment is, how good a shot is | Events |
| **Instant estimate (Gaussian process)** | The effect of moving a player to *any* spot, at once, with a band | 572 played moves, 7,160 paired runs |
| **Open models compared** | TiZero (open GRF agent) and others, next to our own | — |

---

## Key results

| Question | Result |
|---|---|
| Does the movement model beat a simple guess? | Yes: **1.14 m** error vs **1.51 m** for "keep the same speed" on unseen matches (about **25 % better**) |
| Can we pick the real pass receiver? | Real receiver ranked first **45 %** of the time (chance 10 %, nearest teammate 27 %) |
| Can a real match be replayed in the simulator? | Yes: a 3-minute real goal sequence replayed with players **0.9 m** from reality on average |
| Does an early pass change the outcome? | **+0.40 ± 0.26 goals** per replay in a real attack (the first clear what-if effect) |
| Do the suggested plays work on new replays? | Over 8 real attacks: **51 goals** with the suggested play vs **28** without (480 replays each) |
| Is the instant estimate honest? | The measured result falls inside its 90 % band **92 %** of the time |
| Did model v2 help long runs? | After 30 s the simulated players stay **13.5 m** from reality instead of **19.9 m** (held-out matches) |
| Does the tool say "no" too? | Yes. In the 2-minute demo the coach's move **lowered** the danger (0.51 → 0.44), and the page says so |

---

## Demo videos (in order)

Click a picture to open the video, then use GitHub's **View raw** or download button to play it.

| | Video | What you will see | Length |
|---|---|---|---|
| [![](images/thumbs/00_Proposal_Video_EN.jpg)](videos/00_Proposal_Video_EN.mp4) | **Proposal video** ([English](videos/00_Proposal_Video_EN.mp4) · [Français](videos/00_Proposal_Video_FR.mp4)) | The research proposal: why, what and how | 4 min |
| [![](images/thumbs/Demo_01_Project_Overview.jpg)](videos/Demo_01_Project_Overview.mp4) | **Demo 1 · Introduction, datasets and architecture** | The whole project, from data to the best tactic | 9 min |
| [![](images/thumbs/Demo_02_Real_Match_Replayed_in_GRF.jpg)](videos/Demo_02_Real_Match_Replayed_in_GRF.mp4) | **Demo 2 · A real match replayed in the simulator** | 3 minutes of a real Bundesliga goal sequence, rebuilt in GRF | 3 min |
| [![](images/thumbs/Demo_03_Model_vs_Model_Argentina_v_France.jpg)](videos/Demo_03_Model_vs_Model_Argentina_v_France.mp4) | **Demo 3 · Model vs model: Argentina v France** | Two team models, learned from World Cup tracking, play each other | 5 min |
| [![](images/thumbs/Demo_04_What-If_Early_Pass.jpg)](videos/Demo_04_What-If_Early_Pass.mp4) | **Demo 4 · First what-if: the early pass** | Same real attack, side by side: no change vs pass forward at once | 12 s |
| [![](images/thumbs/Demo_05_Player_Models.jpg)](videos/Demo_05_Player_Models.mp4) | **Demo 5 · Player models** | What the models learned about one player: runs, ball losses, where to win the ball | 2 min |
| [![](images/thumbs/Demo_06_Coach_Run.jpg)](videos/Demo_06_Coach_Run.mp4) | **Demo 6 · Coach run** | The coach sends a player to a spot; real run vs model run | 1.5 min |
| [![](images/thumbs/Demo_07_Coach_Run_That_Scores.jpg)](videos/Demo_07_Coach_Run_That_Scores.mp4) | **Demo 7 · A coach run that scores** | A run into the box that turns into a goal in the simulator | 1.5 min |
| [![](images/thumbs/Demo_08_Coach_Lab_Tactics_Board.jpg)](videos/Demo_08_Coach_Lab_Tactics_Board.mp4) | **Demo 8 · Coach Lab tactics board** | 10 steps: drag a player, instant estimate, replay, result, instructions, suggested play, briefing, season view | 7.5 min |
| [![](images/thumbs/Demo_09_Player_Demo_Klaus.jpg)](videos/Demo_09_Player_Demo_Klaus.mp4) | **Demo 9 · Player demo: Klaus** | One player's card, five coach instructions, the best one, in 3D | 11 min |
| [![](images/thumbs/Demo_10_Best_Move_for_Klaus.jpg)](videos/Demo_10_Best_Move_for_Klaus.mp4) | **Demo 10 · Best move for Klaus** | Short clip: diagonal run to the box, danger 0.21 → 0.41 | 1 min |
| [![](images/thumbs/Demo_11_Coach_Pauses_the_Match_2_Min_What-If.jpg)](videos/Demo_11_Coach_Pauses_the_Match_2_Min_What-If.mp4) | **Demo 11 · The coach pauses the match (latest)** | Pause anywhere, move two players, play on for 2 minutes, read the result and how far to trust it | 7 min |

---

## Presentations (in order)

| # | Presentation | Phase | What it covers |
|---|---|---|---|
| 1 | [Introduction and datasets](presentations/01_Introduction_and_Datasets.pptx) | Oct 2026 | Project flow, real data sources, Key States, graphs, first GNN + GRU results |
| 2 | [Key States and graphs](presentations/02_Key_States_and_Graphs.pptx) | Oct 2026 | Key State definition, graph types, the ball-owner pass graph, next datasets |
| 3 | [Real match in GRF and first what-if](presentations/03_Real_Match_in_GRF_and_First_What-If.pptx) | Nov 2026 | Replaying real matches in the simulator, the 3D viewer, team models, first what-if results |
| 4 | [Models at scale · progress update](presentations/04_Models_at_Scale_Progress_Update.pptx) | Nov 2026 | Fairer models, what-if at scale, from TV video to positions, model vs model |
| 5 | [Open models and own models](presentations/05_Open_Models_and_Own_Models.pptx) | Nov 2026 | 16 models in the system (open and our own), what improved, honest findings |
| 6 | [Project proposal · Tactics AI](presentations/06_Project_Proposal_Tactics_AI.pptx) | Nov 2026 | The full proposal (the slides behind the proposal video) |
| 7 | [Player models and coach run](presentations/07_Player_Models_and_Coach_Run.pptx) | Nov 2026 | From player models to coach what-ifs, and how a club would use them |

---

## Project timeline

```mermaid
timeline
    title From tracking data to a coach's what-if
    October 2026 : Data layer (DFL, World Cup, SkillCorner)
                 : Key States and graphs
                 : Movement GNN + GRU, pass graph
    Early November : Real matches replayed in GRF
                   : 3D viewer
                   : Team models, model vs model league
                   : First what-if (early pass)
    Mid November : What-if at scale
                 : TV video to positions
                 : Open models (TiZero) compared
    Late November : Player models (role + personal)
                  : Coach run and Coach Lab tactics board
                  : Instant estimate, suggested plays
    December 2026 : Pause any moment, move up to 3 players
                  : Runs of up to 2 minutes
                  : Model v2 (noise-robust), drift test
```

---

## Honest limits

- **A simulator is not the real match.** The simulated players stay close to reality for the first seconds; after that the simulator plays its own realistic version of the game. That is why we always compare two simulated versions with the same luck, never the simulation against what really happened after the pause.
- **Luck needs many replays.** 8 replays give a first answer; a decision needs 24 or more. Ideas that look good are re-checked on replays they have never seen.
- **Small personal corrections.** Most players have only a few matches of tracking data, so their personal layer is small and the role layer does most of the work.
- **A trust light per moment.** When the real attack lies outside what the models produce, the page shows red and says so, instead of selling a number.

---

## Access to the code

The code, the trained models and the data pipelines are in a **private repository**. Please contact the author for access.

*Research project · De Vinci Research Center (DVRC), ESILV · 2026*
