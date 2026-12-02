# Demo video: your run sheet and script

This is everything you need to record the 2–5 minute demo video (target **about 4:30**). It covers what to
set up, what to click, and what to say. All numbers come from the real demo run (copied at the bottom) and
from [`HANDOFF.md`](HANDOFF.md).

What the video is graded on, and where this plan covers it:

| Rubric item | Points | Covered by |
|---|---|---|
| Overview | 5 | title and pipeline slides: topic, your name, clear steps |
| Progress | 5 | progress slide and the GitHub tab |
| Feature demo | 10 | terminal call list and dashboard: clear input and output, a hit, and a miss (what works and what doesn't) |

---

## 1. Before you record (setup checklist)

**1. Open a terminal in the project and check that everything works.** Copy and paste these lines one at a time:

```bash
cd ~/Desktop/"Cosc 329"/COSC-329-Project
source .venv/bin/activate
pytest -q
```

The last line runs the automated tests. It takes about 30 seconds and should end with `36 passed`. The
warnings above that line are normal.

**2. Warm up the demo command.** Run it once so the computer has everything loaded:

```bash
python -m src.predict --module AAA --presentation 2014J --cutoff midterm --capacity 0.10
```

It takes about 15–20 seconds and prints a list of 34 students. The data cache is already built, so it will
be just as fast when you record.

**3. Open the three browser tabs, in this order:**

```bash
open docs/demo_slides.html
open dashboard/index.html
open https://github.com/frostbitcactus/COSC-329-Project
```

- **Slides tab:** click once on the slides and press **F** for full screen. Use **→** for the next slide,
  **←** to go back, and **Home** to jump to the title slide.
- **Dashboard tab:** it opens on **AAA 2014J** with the capacity slider at 10% and outcomes hidden. That is
  the state you want. If you've played with it, reload the page (**Cmd R**) to reset it.
- **GitHub tab:** stay at the top of the README.

**4. Set up the terminal so it reads well on video.**
- **Font size:** about **15–16 pt**. Use Terminal → Settings → Profiles → Text → Font, or just press **Cmd +**
  and **Cmd −**. The call list is 155 characters wide. Make the window full width, then check that row 1 of
  the list fits on one line. 18 pt is nicer to read but will wrap on a laptop screen.
- **Dark theme:** in Terminal → Settings → Profiles, choose **Pro** and click **Default**.
- Type `clear` so you start with an empty screen.

**5. Clean up the screen.**
- Turn on **Do Not Disturb**: Control Center (top-right menu bar) → Focus → Do Not Disturb.
- Close Slack, mail, Messages and any unrelated browser tabs.
- Hide the desktop icons. In Finder → View, untick "Show Desktop" if you have that option, or just keep the
  browser and terminal full screen.

**6. How to record on a Mac.**
- Press **Cmd Shift 5** (or QuickTime Player → File → New Screen Recording).
- Click **Options** and set the microphone to "MacBook Microphone", or your headset if it's better.
- Choose **Record Entire Screen** and click **Record**. To stop, click the stop button in the menu bar.
- You can record the slides and the live demo as **separate takes** and join them later (QuickTime → Edit →
  Add Clip to End). If you stumble, pause a second and redo the sentence, then cut the mistake in editing.
- OBS Studio also works if you already use it.

---

## 2. Run sheet

| Time | On screen | What you do |
|---|---|---|
| 0:00–0:20 | Slides, slide 1 (title) | Nothing to click. Say the intro. |
| 0:20–1:00 | Slide 2, "How it works" | Press **→** once. Move the mouse along steps 1 to 5 as you talk. |
| 1:00–1:30 | Slide 3, "Progress", then the GitHub tab | Press **→**. After the progress lines, switch to the **GitHub tab** (Cmd Shift ]) and scroll the README slowly. |
| 1:30–3:15 | Terminal | Switch to the terminal (Cmd Tab). Type the demo command and press Enter. When the list prints, point at row **1** (#164), scroll down to row **28** (#317), then scroll to the bottom and point at **HOW DID WE DO**. Then type `clear`, press Enter, type `pytest -q` and press Enter. |
| 3:15–4:15 | Dashboard tab | Drag the **capacity slider** from 10% to 20%, pause, and drag it back to 10%. Scroll the call list down to row **29** and click **#190**. Point at the timeline. Turn on **Reveal outcomes**. Point at the amber **Distinction · miss** badge. |
| 4:15–4:30 | Slides tab, title slide | Switch to the slides and press **Home**. Say the limitation and thank the viewer. |

---

## 3. Word-for-word script (about 640 words, about 4:30 spoken)

Read it in a normal, relaxed voice, as if you're explaining it to classmates. Things in **[brackets]** are
actions, not words.

### 0:00–0:20 · Title slide

Hi, I'm Ammaar, and this is my COSC 329 project, *The Advisor's Monday*. The question is simple: halfway
through an online course, which students are going to fail or drop out, and who should an academic advisor
call first, while there's still time to help?

### 0:20–1:00 · "How it works"

**[press →]** I used the Open University Learning Analytics Dataset: about thirty-two and a half thousand
course registrations across 22 course offerings, with every click on the course website and every
assignment. **[point at step 2]** The key rule is that I stop the clock at the midterm and only use data
from before that day. Otherwise the model would be cheating by looking at the future. **[step 3]** From that
I build features: how much each student clicks, how long since they last logged in, their assignment marks,
and a "student type" from k-means clustering. **[step 4]** I compared five models, tested 25 times with
10-fold cross-validation. XGBoost did best, with an AUC of 0.905, where 0.5 would be a coin flip.
**[step 5]** The last step turns the predictions into a ranked call list.

### 1:00–1:30 · Progress, then GitHub

**[press →]** Where it stands: the whole pipeline is done, with five models, 1,250 test runs, the extra
test splits, six ablation experiments, fairness and cost-benefit checks, the demo, a dashboard, and 36
automated tests. The written report is in progress. **[switch to the GitHub tab and scroll the README]**
Everything's in this repo, with setup steps, the results tables and the figures.

### 1:30–3:15 · Terminal demo

**[switch to the terminal, type the command, press Enter]** This is the main feature, the advisor's call
list. I'm asking for course AAA, the October 2014 class, at the midterm, and saying the advisor has time to
call 10% of the students. The model trains on the other 21 offerings, so it has never seen these students.
It takes about fifteen seconds.

**[output appears; point at the header]** The midterm here is day 117, and 332 students are still enrolled.
The model isn't told who ends up failing. That's only used to check it at the end.

**[point at row 1]** Here's the list: 34 students. Number one is student 164, with over 99% risk, a
"fader". The reasons are in plain English: nothing submitted with three assignments due, and no clicks in
99 days. They logged in for the first few weeks, then disappeared, and they failed.

**[scroll down; point at row 28]** Further down is student 317, at 75%, an "early quitter". Their
assignment marks were carried over from an earlier attempt, so on paper their grades looked fine. But before the
midterm they had clicked only 13 times. The model caught them from activity alone, and they failed.

**[scroll to the bottom; point at HOW DID WE DO]** Now the check. 82% of the 34 calls went to a student who
really did fail or withdraw. The class rate is 24%, so that's about three and a half times better than
calling at random. The catch is that the list only holds 35% of the 79 at-risk students. That's the price
of only calling 10%.

**[type `clear`, press Enter, type `pytest -q`, press Enter]** And the automated tests: **[wait for the
result]** all 36 pass.

### 3:15–4:15 · Dashboard

**[switch to the dashboard tab]** Here's the same model in an interactive dashboard, with the same
students in the same order. **[drag the capacity slider from 10% to 20%]** If the advisor can call 20%
instead, we catch 54% of at-risk students instead of 35%. But only 64% of calls reach someone at risk, down
from 82%. **[drag it back to 10%]**

**[scroll the list to row 29 and click #190]** Now a miss. Student 190, at 74% risk. **[point at "Why flagged" on the right]** The reasons: activity
down 98% in the last two weeks, and no clicks in 23 days. **[point at the timeline]** You can see it here:
busy most of the term, then nothing at the end. **[turn on Reveal outcomes]** And what actually happened?
**[point at the amber badge]** A Distinction. They'd scored 82 and 90 on the first two assignments, and they
just went quiet near the deadline. To the model, a break looks exactly like giving up. That call would have
been a friendly check-in, which isn't harmful, but it shows the model sees clicks, not people.

### 4:15–4:30 · Close

**[switch to the slides, press Home]** The main limitation: most students at the top of the list stopped
weeks ago, so the model is best at spotting students who are already gone. Catching them earlier is the next
step. Thanks for watching.

---

## 4. If something goes wrong

- **The command is slow, or the wait feels long on camera.** Keep talking, or stay silent and cut the wait
  in editing. If it takes more than a minute, run `source .venv/bin/activate` again and make sure you're in
  the project folder.
- **`pytest -q` says "command not found".** You skipped `source .venv/bin/activate`. Run it, then try again.
  Or use `.venv/bin/python -m pytest -q`.
- **The dashboard doesn't open or looks blank.** Try another browser: right-click `dashboard/index.html` in
  Finder → Open With → Chrome, Safari or Firefox. If nothing works, show the screenshots in
  [`docs/img/`](img/) instead: `dashboard.png` is the default view, and `dashboard_revealed.png` shows #190
  with outcomes revealed. Narrate them the same way.
- **You clicked the wrong student, or the reveal is already on.** Reload the page (Cmd R). It resets to
  AAA 2014J, 10%, outcomes hidden.
- **You're running over time.** Cut these, in this order:
  1. the student 317 paragraph (about 15 s);
  2. the GitHub tab (just say "everything's in the repo" on the progress slide);
  3. the `pytest -q` run (say "and all 36 tests pass" over the progress slide instead);
  4. step 3 of the "How it works" slide.

  Never cut the miss (student 190). It's the "what doesn't work" part of the rubric.

---

## 5. Reference: full console output of the demo

This is what the demo command printed (`results/demo/AAA_2014J_console.txt`), so you can rehearse without
running it. Your runtime line will say about 15–20 s.

```text
================================================================================================
 THE ADVISOR'S MONDAY — AAA 2014J   cutoff: midterm (day 117)   model: xgb (calibrated)
 Students still enrolled at the cutoff: 332    actual at-risk rate: 23.8% (shown for evaluation only)
 Trained on 24,196 registrations from the other 21 presentations
================================================================================================
 CALL LIST — top 10% by risk (34 students)

   #  student   risk  archetype       reasons
 ---  -------  -----  --------------- ----------------------------------------------------------
   1  #   164   >99%  faders          nothing submitted (3 due); no clicks in 99 days; clicks down 82% vs. cohort
   2  #   231   >99%  faders          avg score 9 vs. cohort 60, missed TMA 2 +1; no clicks in 65 days; clicks down 87% vs. cohort
   3  #    68   >99%  faders          avg score 13 vs. cohort 60, missed TMA 2 +1; clicks down 99% vs. cohort; no clicks in 83 days
   4  #    71   >99%  faders          avg score 5 vs. cohort 60, missed TMA 2 +1; no clicks in 98 days; clicks down 97% vs. cohort
   5  #   160   >99%  faders          nothing submitted (3 due); no clicks in 83 days; activity down 96% in last 2 weeks
   6  #   197   >99%  faders          nothing submitted (3 due); no clicks in 60 days; clicks down 85% vs. cohort
   7  #   235   >99%  faders          avg score 7 vs. cohort 60, missed TMA 2 +1; no clicks in 63 days; activity down 89% in last 2 weeks
   8  #   244   >99%  faders          nothing submitted (3 due); no clicks in 94 days; clicks down 100% vs. cohort
   9  #   325    99%  faders          avg score 14 vs. cohort 60, missed TMA 2 +1; no clicks in 62 days; activity down 94% in last 2 weeks
  10  #   137    98%  faders          avg score 15 vs. cohort 60, missed TMA 2 +1; activity down 98% in last 2 weeks; no clicks in 24 days
  11  #    24    98%  steady          nothing submitted (3 due); no clicks in 50 days; activity down 88% in last 2 weeks
  12  #   133    98%  faders          avg score 17 vs. cohort 60, missed TMA 2 +1; no clicks in 63 days; activity down 95% in last 2 weeks
  13  #   286    94%  faders          avg score 40 vs. cohort 60, missed TMA 3; clicks down 100% vs. cohort; no clicks in 107 days
  14  #   192    94%  steady          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 30 days; activity down 87% in last 2 weeks
  15  #    67    94%  faders          avg score 36 vs. cohort 60; clicks down 86% vs. cohort; no clicks in 66 days
  16  #   290    91%  steady          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 20 days; 2 late submission(s)
  17  #    90    91%  steady          avg score 33 vs. cohort 60, missed TMA 3; activity down 97% in last 2 weeks; 2 late submission(s)
  18  #    80    89%  faders          nothing submitted (3 due); activity down 87% in last 2 weeks; repeat attempt (1 previous)
  19  #   161    88%  steady          avg score 13 vs. cohort 60, missed TMA 2 +1; activity down 97% in last 2 weeks; repeat attempt (1 previous)
  20  #   184    80%  faders          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 36 days; activity down 96% in last 2 weeks
  21  #   135    80%  steady          avg score 12 vs. cohort 60, missed TMA 1 +1; clicks down 74% vs. cohort; registered later than most (day -37 vs. -66)
  22  #    13    77%  steady          avg score 34 vs. cohort 60, missed TMA 3; no clicks in 22 days; activity down 94% in last 2 weeks
  23  #   177    77%  steady          avg score 13 vs. cohort 60, missed TMA 2 +1; clicks down 72% vs. cohort; heavy load (120 credits)
  24  #    89    77%  steady          avg score 12 vs. cohort 60, missed TMA 2 +1; 1 late submission(s); registered later than most (day -38 vs. -66)
  25  #     1    76%  steady          avg score 29 vs. cohort 60, missed TMA 3; activity down 60% in last 2 weeks; 1 late submission(s)
  26  #   127    75%  steady          avg score 15 vs. cohort 60, missed TMA 2 +1; clicks down 44% vs. cohort; activity down 21% in last 2 weeks
  27  #    17    75%  steady          avg score 33 vs. cohort 60, missed TMA 3; activity down 88% in last 2 weeks; clicks down 26% vs. cohort
  28  #   317    75%  early quitters  no clicks in 80 days; clicks down 98% vs. cohort; few forum clicks (4 vs. cohort 86)
  29  #   190    74%  steady          activity down 98% in last 2 weeks; no clicks in 23 days; registered later than most (day -38 vs. -66)
  30  #   214    74%  steady          avg score 25 vs. cohort 60, missed TMA 3; clicks down 76% vs. cohort; few forum clicks (15 vs. cohort 86)
  31  #   124    66%  steady          avg score 41 vs. cohort 60, missed TMA 3; activity down 92% in last 2 weeks; no clicks in 12 days
  32  #    38    66%  faders          avg score 30 vs. cohort 60, missed TMA 3; clicks down 61% vs. cohort; activity down 45% in last 2 weeks
  33  #   254    66%  steady          avg score 24 vs. cohort 60, missed TMA 3; activity down 30% in last 2 weeks; heavy load (300 credits)
  34  #   311    66%  faders          avg score 19 vs. cohort 60, missed TMA 3; few forum clicks (3 vs. cohort 86); activity down 79% in last 2 weeks
================================================================================================
 HOW DID WE DO (true outcomes revealed)
   precision@10%: 82.4% of the 34 students called did fail/withdraw (base rate 23.8%)
   recall@10%:    the list contains 35.4% of all 79 at-risk students
   expected-utility threshold C/(eV) = 1/(0.3×10) = 0.33: 106 students (31.9%) exceed it; 50.9% of them were truly at risk
   (runtime 14 s)
================================================================================================
```

Facts behind the rows you talk about, so you can answer questions:

| Row | Student | Risk | Type | What happened | Extra detail |
|---|---|---|---|---|---|
| 1 | #164 | >99% | fader | **Fail** | 134 clicks, all in the first 3 weeks; none of the 3 assignments submitted |
| 28 | #317 | 75% | early quitter | **Fail** | marks 60, 53 and 68 carried over from an earlier attempt; 13 clicks before the cutoff |
| 29 | #190 | 74% | steady | **Distinction** (the miss) | 732 clicks; scored 82 and 90 on assignments 1–2 (class median about 70); silent for the last 23 days and no assignment 3 by the cutoff |

Dashboard values for AAA 2014J:
- **At 10%:** 34 calls, 82% precision, 35% recall, 51 at-risk students missed, expected net utility +54.1.
- **At 20%:** 67 calls, 64% precision, 54% recall, 36 missed, +76.1.
