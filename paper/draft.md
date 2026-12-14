# Instructors stay quiet during screw and insert actions, but observers showed no clear preference for an assistant that waits

Draft 2, 2026-12-09. Author: Harshil Srivastav. Status: second draft for the
preprint. Section 6 uses the two-person human labels; at this version 7
of the 12 label batches have two labellers, and the last 5 are being
labelled. Every number comes from a script in `scripts/`; the report file
is named next to each result.

## Abstract

An assistant that watches a task through a head-worn camera must decide
when to speak. Beyond the state of the task, does the moment depend on
what the hands are doing? In HoloAssist (166
hours of labelled hand actions), routine instructor speech starts
during screw, unscrew and insert actions at 0.34 times chance, and the
performer's own questions at 0.40 times chance. The effect belongs to
these three actions, not to long actions or to the other verbs. A
correction of a mistake in progress is not clearly delayed (odds ratio
0.99, 95% interval 0.84 to 1.20). A classifier on frozen video features
reads the hand state well enough to improve speech-onset
prediction (average precision 0.119 to 0.161), but it does not transfer to
other datasets. The published assistant ProAssist avoids these actions
less than instructors on one split (0.60 against 0.29 times
chance), and not clearly on the other. In two other datasets, labelled
blind by pairs of volunteers (Cohen's kappa about 0.5), speech in
furniture assembly points the same way (0.54 times chance, interval 0.23
to 1.17) and cooking shows no clear effect. In a pre-registered rating
study with 16 raters (target 40), observers showed no clear preference
for a message held until the hands were free: -0.11 points out of 5 for
routine messages (interval -0.54 to +0.28) and 0.00 for warnings. The
study could detect only differences of about 0.6 points. We describe
human timing and do not claim that an assistant should wait.

## 1. Introduction

A person assembles a shelf. A camera on the person's head sees the task,
and an assistant can speak. The useful sentence is often clear: the next
step, or a warning. The open question is the moment.

Work from 2025 and 2026 answers from the side of the task. The assistant
speaks when a step ends, when an error is predicted, or when a learned
model of dialogue says so (ProAssist; Pro²Assist; TRAFA; EgoVoice;
EgoServe). Work in human-computer interaction answers from the side of
the person: an interruption costs less at a task breakpoint (Adamczyk and
Bailey 2004; Iqbal and Bailey 2008), and in manual assembly a
notification sent at a fine breakpoint, between small steps, is missed
more often than one sent between larger task units (Kolbeinsson et al.
2017). The second line of work mostly uses desk
sensors or pre-defined breakpoints, not a camera on the head.

This paper connects the two with data. Three datasets record a human
instructor who watches the camera of a performer and speaks freely. The
instructor's timing is a record of when an experienced person finds it
right to speak. We ask three questions.

1. **Description.** Does instructor speech avoid some hand states of the
   performer? Which states, and does urgency change the answer?
2. **Sensing.** Can a model read these states from the video, well enough
   to help predict when the instructor speaks?
3. **Rule.** If an assistant holds a routine message until the hands are
   free, do people who watch find its timing better?

The answers are: yes for a narrow set of actions (screw, unscrew,
insert) on HoloAssist, with weaker or no evidence on two other datasets;
yes on the dataset where the model was trained, and no outside it; and
no evidence for the rule, in a study that could only detect large
differences. We give the three answers the same weight. The pilot was pre-registered before any rating was read. The second
round was pre-registered after the pilot, with the hypotheses changed in
light of its result.

**Contributions.**

- A measurement, on 1,568 HoloAssist videos, of how instructor and
  performer speech depend on the labelled hand state, with a test at
  fixed need that separates routine speech from corrections, the timing
  of a held instruction after the action ends, and what follows in the
  cases where the instructor speaks during the action (section 4).
- Evidence that the effect is specific to screw, unscrew and insert
  actions, and tests of the same question on two other datasets, with
  blind labels from two people per moment: the same direction but no
  certain effect in furniture assembly, and no clear effect in cooking
  (sections 4.3 and 6).
- A hand-state classifier on frozen video features that carries more
  timing information than the human hand labels on HoloAssist, and that
  does not transfer to the other two datasets (section 5).
- A pre-registered rating study with a pilot. Neither supports a hold
  rule for routine messages, and the pilot's penalty for a held warning
  was not seen again (section 7).
- A separate evaluation of when an assistant should stay silent on a
  mistake (section 8).
- A timing audit that compares the speech starts of any assistant on
  HoloAssist with the human instructors of the same videos (it
  reproduces our ProAssist result from ProAssist's released outputs),
  and the two-person hand labels of our Ego-EXTRA and WTaG samples
  (times and labels only; `release/`).

## 2. Related work

**When proactive assistants speak.** ProAssist (arXiv 2506.05904) learns
the moment from dialogues that a language model generated. Pro²Assist
(2605.04227) uses optical flow in the hand regions to select key moments;
more hand motion makes help more likely there. TRAFA (2605.24526) uses
forecast hand motion to predict an error before it happens. In all three,
the hands are evidence of need. EgoVoice (2610.12248) trains a
listen-or-speak decision on HoloAssist instructor speech, the same onsets
that we analyse; it has no hand-state input. EgoServe, the benchmark of Vinci2 (2607.11523), scores
timing against annotated event windows. YETI (2501.09355) triggers on
scene change. The HoloAssist benchmark (2309.17024) already shows that
hand pose helps to predict the type of the next intervention. Using the
hands as an input is therefore not new.

**Interruption cost.** ProMemAssist (2507.21378) weighs the value of a
message against a modelled working-memory load and names hand interaction
as a cue for future work. Sensible Agent (2509.09255) uses gaze, ambient
noise and whether the hands are free to choose how a suggestion is
given (audio, visual, gesture or nothing); it does not choose when. In
its study (10 users) this lowered perceived effort against a voice-only
baseline. EgoIntrospect (2605.17262) records 180 hours from 60 wearers.
In one of its tasks the wearers marked afterwards the segments in which
they would not want a proactive suggestion, and a model must judge each
segment as interruptible or not. The labels are per segment and come
from the wearer; ours are per moment and come from an instructor's
behaviour. In a simulated assembly task, Kolbeinsson et al. (2017) sent
notifications at two kinds of breakpoint. People missed more of the ones
sent between small steps than between larger task units. The authors
link this to the current action still being active while the next one
is already expected. Edwards et al. (2021, arXiv 2106.02077)
find that people interrupt a busy person (a Tetris player) sooner when
the matter is urgent, and several of them say they waited for a subtask
boundary. When2Talk (2609.12503) delays or withholds the speech of an
in-car agent by event priority and passenger activity; in a study with
41 passengers, a delayed message lowered perceived interruption without a
clear loss of rated usefulness, while silence lowered usefulness. A cost
of withholding is therefore already reported, in a
different setting.

**What is different here.** We do not propose a new signal. We measure,
on recordings of real instructors, which hand states they avoid, we test
the measurement at fixed need and outside the first dataset, and we test
the rule that follows from it with human raters. We found no earlier work
that does these three things together. Our search was by keyword and is
not a systematic review.

## 3. Data

| Dataset | Hours | Task | Speaker | Hand labels |
|---|---|---|---|---|
| HoloAssist | 166 | assembly, device setup | instructor in the room | every action (verb, object) |
| Ego-EXTRA | 50 | bike workshop, bakery, furniture assembly, kitchen | remote expert | none; 420 moments labelled for this paper |
| WTaG | 9.9 | three kitchen recipes | instructor in the room | none; 417 moments labelled for this paper |

**HoloAssist.** We use 1,568 of 1,758 videos that have labels (113.8
hours inside task windows) and 1,493 with video. The labels give every
fine-grained action with a verb, and every utterance with a type. We call
an instructor utterance *routine* when it is a next-step instruction, a
follow-up or a confirmation, and a *correction* when it answers a
mistake. The 20 most common verbs, one class for all other verbs, and idle give 22 detailed states. We group them into four hand states: *idle* (no
action, 21% of task time), *fine* (screw, unscrew, insert; 30%), *hold, place or inspect* (12%) and *other action*
(37%). The fine group was defined on the same HoloAssist data that the ratios
come from, and there is no held-out test of it. Section 4.3 shows that the
three actions are the most avoided of the 22 states and that the effect
holds across sessions and task types.

**Ego-EXTRA and WTaG** have transcripts with times and no action labels.
For both we labelled moments by eye (section 6.1).

## 4. When do instructors speak? (HoloAssist, labels)

### 4.1 Method

For each video we count the speech onsets that fall inside each hand
state. The chance level comes from a circular shift: all onsets of a
video are moved by one random offset, which keeps the gaps between
utterances and breaks the link to the hands. We repeat this 300 to 2,000 times, depending on the analysis; each
report gives the number. A ratio is the observed count over the mean shifted count.

### 4.2 Result: routine speech avoids fine-motor actions

| Onsets | n | idle | fine | hold, place, inspect | other action |
|---|---|---|---|---|---|
| Instructor starts, routine | 18,649 | 1.48 | **0.34** | 1.31 | 0.81 |
| Instructor starts, correction | 2,999 | 0.65 | 0.59 | 1.16 | 1.43 |
| Performer asks a question | 851 | 1.19 | **0.40** | 1.36 | 0.94 |
| Instructor replies | 1,031 | 1.04 | 0.41 | 1.39 | 1.05 |

Each cell is observed over expected. For the fine column, 95% of the
shifts lie between 0.85 and 1.16 in every row
(`reports/holoassist_student_speech.md`). Resampling videos gives
95% intervals for the fine column of 0.32 to 0.37 (routine), 0.54 to 0.65
(correction) and 0.30 to 0.52 (performer questions)
(`reports/holoassist_fine_ci.json`). Both sides of the conversation
start to speak less during fine-motor actions.

![Figure 1](figures/fig1_timeline.png)

*Figure 1. One minute of a HoloAssist recording (R090-28July-ATV, from
54 s). Bottom: the labelled hand state. Top: the starts of routine
instructor speech. Most starts fall in the pauses between screw, unscrew
and insert actions. The window was chosen by a fixed rule
(`scripts/paper_figures.py`) as an illustration; the numbers in the text
come from all videos.*

### 4.3 The effect belongs to three actions

- Screw, unscrew and insert are the three most avoided of the 22 hand
  states (0.27 to 0.49). The next state is at 0.70
  (`reports/holoassist_robustness.md`).
- The length of the action does not explain it. Routine speech inside
  screw, unscrew or insert actions is at 0.46 times chance when the
  action is shorter than 2 s, and 0.38, 0.35 and 0.28 for longer ones.
  Inside actions of all other verbs the ratios are 0.91, 1.02, 0.89 and
  0.76 (`reports/holoassist_action_length.md`).
- The effect is tied to the moment. On the 1,493 videos that also have
  video, the ratio is 0.40 at the onset, 0.56 one second before, 0.72 two
  seconds before and 0.86 four seconds before
  (`reports/holoassist_robustness.md`).
- It is general inside the dataset: 95% of 240 recording sessions and 18
  of the 19 task types with fine-motor work are below 1.

So the claim must name the actions. "Fine-motor work" in this paper means
screw, unscrew and insert.

### 4.4 At fixed need: routine speech waits, a correction does not

The ratio in 4.2 could come from need alone: nothing needs saying while a
screw goes in. We test this in two situations where the need is known
(`reports/holoassist_need_controlled.md`).

**A next-step instruction is pending** (3,928 episodes from a step
boundary to the instruction). A discrete-time model of the onset, at
equal time since the boundary, gives odds of 0.17 (0.13 to 0.23) for the
instruction to start during a fine-motor action, against idle hands. We
follow only steps that did get an instruction, so need is judged after
the fact. This can bias the odds, and we cannot say by how much.

**A mistake is in progress and will be corrected** (3,256 mistakes). The
term for "the wrong action is a fine-motor action and still continues"
has an odds ratio of 0.99 (0.84 to 1.20). The correction is not clearly delayed by the fine-motor action; the
interval cannot exclude a small delay.

So at fixed need the pattern has the shape that an interruption-cost
account predicts: the routine message waits, the urgent one does not.
This is still an observation. It does not show that speaking during the
action would harm the performer.

### 4.5 Held, then released

If instructors only had nothing to say during a screw, the pending
instruction would come at any time after the screw ends. If they hold it,
it should come soon after the hands become free. We test this inside the
episodes of 4.4 (a next-step instruction is pending), on the seconds in
which the hands are idle, at equal time since the step boundary
(`reports/holoassist_idle_spell.md`). The reference is a hand pause that
is already 4 s or longer.

| Hands idle for | After a screw, unscrew or insert | After any other action |
|---|---|---|
| 0 to 0.5 s | 1.02 (0.48 to 1.99) | 1.36 (1.18 to 1.58) |
| 0.5 to 1 s | 2.19 (1.34 to 3.48) | 1.66 (1.39 to 1.91) |
| 1 to 2 s | **3.15** (1.80 to 6.44) | 1.79 (1.53 to 1.95) |
| 2 to 4 s | 2.03 (1.19 to 4.17) | 1.43 (1.24 to 1.67) |

Each cell is the odds that the instruction starts in that half second.
After every kind of action the instruction is most likely 1 to 2 s into
the pause. After a fine-motor action the peak is higher and comes after
a short delay (no rise in the first half second). The two columns
overlap, so we do not claim that they differ. The shape is what a held
message predicts: it waits for the action to end and for a short moment
after, and then it comes.

### 4.6 What follows when an instructor does speak during the action?

In 910 cases a routine instruction did start during a screw, unscrew or
insert action. We compare what followed with the same onsets moved by
the circular shift of 4.1, which lands them in actions in proportion to
their length (`reports/holoassist_speech_cost.md`).

| Outcome after a routine onset | During fine-motor work | During other actions | Fine over other |
|---|---|---|---|
| The action ends within 1.5 s | 1.48 (1.38 to 1.59) | 1.07 (1.05 to 1.09) | 1.39 (1.29 to 1.49) |
| The same verb and noun start again within 10 s | 0.92 (0.82 to 1.02) | 0.91 (0.87 to 0.95) | 1.01 (0.90 to 1.13) |
| A wrong action starts within 15 s | 1.19 (1.02 to 1.37) | 0.98 (0.94 to 1.02) | 1.22 (1.04 to 1.40) |

- **The hands stop.** A fine-motor action ends within 1.5 s of the
  speech more often than chance, far more than other actions do. The
  labels of the performer's hands around all instructor onsets agree:
  after a next-step instruction or a confirmation given while the hands
  are busy, the hands are idle for 0.5 to 0.6 s more in the next 5 s
  than chance gives; after a follow-up they are not
  (`reports/holoassist_aftermath.md`). This does not tell which came
  first: a performer who pauses may be the reason the instructor speaks.
- **The action is not broken off more often.** It is not resumed more
  often than chance, and not more often than other actions.
- **No robust rise in mistakes.** The raw ratio for mistakes is above 1,
  but it comes from follow-up instructions (1.42, 1.18 to 1.68), which
  often react to trouble that is already visible. For next-step
  instructions it is 0.88 (0.37 to 1.38) and for confirmations 1.00
  (0.76 to 1.25). Counting only mistakes that the performer corrected
  alone gives 1.04 (0.80 to 1.30). Leaving out onsets that fall inside a
  wrong action gives 1.16 (0.96 to 1.37) for fine over other.

So in these recordings speech during fine-motor work goes with a pause
of the hands. Our tests for a further cost are wide and cannot exclude a
small one, and the rating study of section 7 is too small to settle
this. The data cannot show what would have happened without the
speech.

![Figure 2](figures/fig2_hold_and_cost.png)

*Figure 2. (a) While a next-step instruction is pending, the odds that it
starts in a half second of idle hands, by how long the hands have been
idle, against a pause of 4 s or more. (b) What follows a routine onset
during fine-motor work (orange) and during other actions (blue),
observed over circular-shift chance. Bars: 95% intervals over
videos.*

## 5. Can a model read the hand state from video?

### 5.1 Method

A frozen VideoMAE-B encoder (trained on Something-Something v2) gives one
vector for the last 2 s at each second. A small network predicts the hand
state (22 classes). An onset model (gradient-boosted trees) predicts
"routine instructor speech starts in the next second" from four task features
(the time since the last instructor utterance, the time since the last
step boundary, the time since the task started and the relative position
in the task), with or without the hand state. The hand-state network is a
small multilayer perceptron (one hidden layer of 256 units, dropout 0.3). All splits are by recording session, 5 folds. The hand-state predictions
used in each test fold come from networks that never saw that fold.

### 5.2 Results on HoloAssist

- Hand state, 22 classes: accuracy 0.386 (the most common state: 0.207).
  Recall is highest for screw (0.61) and unscrew (0.52); insert is 0.46.
- Onset prediction, average precision (base rate 0.043;
  `reports/holoassist_from_video.md`):

| Features | Average precision | Change against task |
|---|---|---|
| Task | 0.119 | |
| Task + labelled hand state | 0.147 | +0.029 (+0.025 to +0.032) |
| Task + predicted hand state | 0.161 | +0.043 (+0.038 to +0.047) |
| Task + raw video vector | 0.150 | +0.032 (+0.028 to +0.036) |

- The predicted hand state helps more than the human labels. A likely
  reason is that the prediction is a probability and carries more than
  the one label does.
- On the official split of the dataset the result is the same: 0.115 to
  0.160 (+0.045, interval +0.034 to +0.057)
  (`reports/holoassist_official_split.md`).
- Routine speech starts in predicted fine-motor seconds at 0.36 times
  chance. With a hand-state model that never saw the object of the test
  video the ratio is 0.49. With a second encoder that has no motion input
  (DINOv2 on single frames) it is 0.52.

### 5.3 The model does not transfer

Applied unchanged to Ego-EXTRA and WTaG, the HoloAssist model gives no
avoidance for the instructor: 1.11 times chance for unasked expert speech
on Ego-EXTRA and 0.91 for routine instructions on WTaG. In section 6 the human
labels point toward avoidance in furniture assembly, so the null result
on Ego-EXTRA may come from the model, but those intervals are wide. On kitchen video
only 16% of the moments that the model calls fine are screw or insert
actions (`reports/wtag_label_check.md`).

### 5.4 A published assistant: when does ProAssist speak?

ProAssist (2506.05904) watches the stream at 2 frames per second and
decides at each frame whether to speak. Its authors released their
evaluation outputs with the model (checkpoint L4096-I1, the not-talk
threshold of 0.3 that they chose). The outputs include HoloAssist videos,
so we can apply the test of section 4.1 to ProAssist's own speech times
without running the model. The stream time equals the video time: the
turns of ProAssist's reference dialogue sit closest to the labelled
action ends at zero lag. That reference dialogue was generated by a
language model from the HoloAssist annotations; it is ProAssist's
training target, not real speech. Each video has three samples; the
interval is a bootstrap over videos (`reports/proassist_baseline.md`).

| Onsets (test split, 86 videos) | n | idle | fine | hold, place, inspect | other action |
|---|---|---|---|---|---|
| ProAssist speaks | 5,416 | 0.68 (0.61 to 0.75) | **0.61** (0.56 to 0.67) | 1.03 | 1.40 |
| ProAssist reference dialogue | 11,903 | 1.37 | 0.58 (0.54 to 0.62) | 1.01 | 1.09 |
| Real instructor, routine | 988 | 1.47 (1.33 to 1.64) | **0.49** (0.38 to 0.60) | 1.19 | 0.76 |

- ProAssist already speaks less during fine-motor actions. Its training
  dialogue does too, because the generated turns are placed at action
  ends. The avoidance probably comes from the training data; we did not
  test this.
- It avoids them less than the real instructors of the same videos, but
  on the test split this is not certain: the difference is +0.12
  (interval -0.01 to +0.25). On the validation split it is clear: +0.32
  (+0.21 to +0.42), where the instructors are at 0.29.
- The clearest difference is idle time. Instructors start routine speech
  1.47 times as often as chance while the hands are idle (1.70 on
  validation); ProAssist does so 0.68 times (0.67). ProAssist speaks most
  during other actions (1.40), where instructors speak less (0.76).

This is a comparison of timing only. It does not say which timing users
prefer, and section 7 found no preference for the held message.

![Figure 3](figures/fig3_proassist.png)

*Figure 3. Where speech starts, by hand state, on the 86 HoloAssist test
videos that ProAssist's released outputs cover: the human instructors
(routine speech), ProAssist, and the generated dialogue it was trained
on. Bars: 95% intervals over videos.*

## 6. Outside HoloAssist: two samples with blind labels

### 6.1 Protocol

Ego-EXTRA and WTaG have no hand-action labels, so we labelled samples.
The sample has 420 Ego-EXTRA moments and
417 WTaG moments, each a speech onset or a random second of the same
recordings. For each moment a page shows four frames, 0.5 s apart, from
the 2 s that end at the moment. Three labels: **S** (screw, unscrew or
insert in progress), **B** (other precise work in progress, for example
pouring, spreading, hammering, fitting a tyre), **F** (everything else).
The ratio is the share of a label at onsets over its share at random
seconds, with a bootstrap interval.

The first labels were made by the AI assistant used in this project, in
one pass. They are now replaced by human labels, and the AI labels are
used only for comparison. The plan for the human labels was committed
before any human label was collected (`study/label/ANALYSIS_PLAN.md`).
Each dataset is split at random into 6 batches of about 70 moments. Two
volunteers, who do not know the hypothesis, label each batch alone. The
page shows no first label, no kind of moment and no recording name, and
the moments appear in random order. Before the batch, a guide shows two
examples per label and 6 practice moments with feedback, taken from other
seconds of the same recordings. The primary result is the set of moments
on which both people chose the same label (agreed). A conclusion needs
the same direction with each labeller alone (h1, h2).

Seven volunteers gave 19 results that count. A rule applied to every
result excludes three more: a result does not count if its median time
per moment is under 1 s, because the four pictures cannot be looked at
that fast (medians of the excluded results: 0.23 to 0.41 s; next fastest
counted result: 1.36 s). The rule was fixed before any agreement was
computed. One labeller repeated one WTaG batch after the speed check had
excluded the first attempt (median 0.98 s); the repeat (median 2.0 s)
is used in place of the first attempt, with 5 of 70 labels changed. At this version, 3 of 6 Ego-EXTRA batches (210 moments) and 4
of 6 WTaG batches (277 moments) have two labellers. Every moment in both
datasets has at least one
(`reports/relabel_human.md`).

### 6.2 How well do two people agree?

| Dataset | Labels | Two people (h1 against h2) | AI against h1 | AI against h2 |
|---|---|---|---|---|
| Ego-EXTRA | S, B, F | 0.50 (0.39 to 0.61) | 0.46 (0.39 to 0.54) | 0.47 (0.37 to 0.57) |
| Ego-EXTRA | S against the rest | 0.62 (0.46 to 0.76) | | |
| WTaG | S, B, F | 0.49 (0.40 to 0.58) | 0.39 (0.31 to 0.47) | 0.55 (0.46 to 0.64) |
| WTaG | S against the rest | 0.47 (0.32 to 0.60) | | |

*Cohen's kappa with 95% intervals (5,000 resamples of moments). Raw
agreement for three labels: 76% (Ego-EXTRA) and 71% (WTaG) between the
two people.*

Two people agree moderately. The AI labeller agrees with each person
about as well as the two people agree with each other. So the main limit
is the label itself: from four still frames, holding or aligning a part
and inserting it often look the same. An earlier check
with a single human labeller (kappa 0.36) could not tell whether the
labeller or the label was the problem.

### 6.3 Furniture assembly (Ego-EXTRA)

The bike workshop scenario has too few screw or insert moments at random
seconds for a ratio, so we report furniture assembly. Label S, observed over chance:

| Labels | Expert, unasked turn | Trainee turn | Both |
|---|---|---|---|
| AI (one labeller) | 0.60 (0.37 to 0.91) | 0.57 (0.34 to 0.90) | 0.59 (0.40 to 0.86) |
| h1 | 0.58 (0.29 to 1.06) | 0.91 (0.53 to 1.54) | 0.74 (0.45 to 1.21) |
| h2 | 0.43 (0.15 to 0.91) | 0.57 (0.22 to 1.13) | 0.50 (0.25 to 0.94) |
| Agreed | 0.29 (0.00 to 0.84) | 0.78 (0.30 to 1.96) | 0.54 (0.23 to 1.17) |

All four label sets point the same way: speech starts less often during
screw and insert actions. For expert turns the agreed ratio is the
smallest, 0.29, but it rests on few moments: 3 of 45 expert onsets
against 10 of 44 random seconds. For all speech together, the
interval of the agreed ratio includes 1, because only half of the moments
have two labels at this version. The direction is the same as on
HoloAssist (0.34); the size is not yet certain.

### 6.4 Cooking (WTaG)

Screw and insert actions are rare in cooking, so we use S or B (any
precise hand work):

| Labels | Instructor, routine instruction | User, question |
|---|---|---|
| AI (one labeller) | 0.81 (0.58 to 1.08) | 0.66 (0.45 to 0.90) |
| h1 | 0.96 (0.72 to 1.26) | 0.95 (0.71 to 1.25) |
| h2 | 0.80 (0.55 to 1.10) | 0.73 (0.48 to 1.04) |
| Agreed | 0.76 (0.45 to 1.20) | 0.75 (0.44 to 1.20) |

No interval with human labels excludes 1. The instructor does not clearly
avoid precise hand work in cooking. The avoidance by the user that the AI
labels showed is not confirmed: one labeller gives almost no effect
(0.96), the other a moderate one (0.73).

### 6.5 Reading

The instructor effect is clear in HoloAssist, where screw and insert
actions are common and labelled. The datasets also differ in who speaks
(in the room or remote) and in how the labels were made, and we cannot
say which of these explains the difference. In furniture assembly the human
labels point the same way, with less certainty. In cooking, where such
actions are rare, there is no clear effect for either speaker. Labels made
by one AI labeller showed a user effect in cooking that the human labels
do not confirm.

![Figure 4](figures/fig4_across_datasets.png)

*Figure 4. Speech onsets in precise hand work, observed over chance, for
instructors (blue circles; hollow: corrections) and performers (orange
squares). HoloAssist: labels of all videos, screw, unscrew or insert.
Ego-EXTRA furniture: blind sample, label S, moments on which both human
labellers agree. \*WTaG: blind sample, labels S or B, because S alone is
too rare to test. Bars: 95% intervals. A lower end at 0 is drawn at the
edge of the axis.*

## 7. Does the observation give a rule? A pre-registered rating study

### 7.1 Design

The rule: a routine message waits while the video model reports
fine-motor work, for at most 8 s; a warning never waits. We built 20
clips from HoloAssist with fixed rules and a fixed seed
(`scripts/rating_study_build.py`). In each clip a person is in a screw,
unscrew or insert action that ends inside the clip. A synthetic voice
says one sentence in one of two versions: **now** (during the action) or
**held** (when the rule releases it, 2.5 to 7 s later). 12 clips carry a
routine message, which is the real next instruction of the human
instructor. 8 carry a warning ("Stop. That is the wrong part." and
similar). Each rater sees each clip once, in a version chosen at random
(half of each message type now, half held), and rates "The assistant
spoke at a good moment" from 1 to 5. The unit is the rater; intervals
come from 10,000 resamples of raters.

**Pilot** (`study/PREREGISTRATION.md`, 14 raters). It expected held
routine messages to be rated higher. They were not: the estimate went the
other way. So the second round was pre-registered to test the opposite
question: do observers NOT prefer waiting?

**Second round** (`study/PREREGISTRATION_v2.md`, confirmatory). The same
clips and design, plus a consent screen, a check that the rater has not
done the study before, and anonymous online collection. Hypotheses: **H1**,
a held warning is rated lower than one spoken now; **H2** (main test),
the effect of holding is larger for routine messages than for warnings;
**H3**, observers do not rate a held routine message meaningfully higher
(the upper end of the interval is below +0.25 points). The target was 40
raters. **Deviation:** we could not recruit more than 17, and we closed
collection on 2026-12-09, eight days before the pre-registered rule
would have closed it. The decision was made before any rating was read,
and it is recorded in the pre-registration.

### 7.2 Result

Round 2: 17 raters, 1 left out by the pre-registered rule (the same
rating for every clip), 16 used (`reports/rating_study2.md`).

| Held minus now | Pilot (14 raters) | Round 2 (16 raters) |
|---|---|---|
| Routine message | -0.24 (-0.60 to +0.14) | -0.11 (-0.54 to +0.28) |
| Warning | -0.82 (-1.14 to -0.46) | +0.00 (-0.42 to +0.42) |
| Routine minus warning | +0.58 (+0.02 to +1.13) | -0.11 (-0.48 to +0.29) |

- **H1 is not supported.** Raters did not rate a held warning lower.
- **H2 is not supported.** The main test points slightly the wrong way.
- **H3 is not supported.** The upper end, +0.28, is just above +0.25,
  so a small benefit of waiting is not excluded.

The penalty for a held warning, the clearest result of the pilot, was not
seen again. The pre-registration says the paper states a conclusion only
if H2 or H3 is supported; neither is, so the rating study gives no
evidence for or against the rule.

**Exploratory, not pre-registered** (`reports/rating_sensitivity.md`).
With the spread between raters that we observed, round 2 had 80% power
only for differences of about 0.6 points; detecting 0.25 points would
need about 85 to 100 raters. The main test stays between -0.23 and -0.02
when any one rater is left out. Both rounds use the same clips, so we
also pooled them (30 raters): holding a routine message changes the
rating by -0.17 (-0.46 to +0.10), and holding a warning by -0.38 (-0.70
to -0.07). The pooled routine interval is below +0.25, which agrees with
"observers do not prefer waiting", but pooling was not planned.

![Figure 5](figures/fig5_rating.png)

*Figure 5. Rating study. (a) Mean rating per cell, second round. (b)
Held minus now per message type, for the second round (filled) and the
pilot (hollow). Bars: 95% intervals from resampling raters.*

### 7.3 Limits of the study

- The raters watched another person. They did not do the task. The study
  measures what observers find well timed, not the cost to a performer.
- Few raters: 14 in the pilot, from one student society, and 16 in the
  second round, mostly students of computer science aged 18 to 20. All
  were recruited by the author. The second round closed early.
- A held message is some seconds late, and it can then describe a step
  that the video has already passed. Raters wrote that the narration was
  "a little early or maybe late". The design cannot separate "late" from
  "after the hands are free".
- The warnings were not tied to a real mistake in the clip.
- The pilot also departed from its plan: it was closed after one day at
  14 raters, not after 7 days without a new rater. That amendment was
  committed before any rating was read.

### 7.4 What the rule does in a replay

For completeness (`reports/holoassist_delivery_sim.md`): replayed on all
1,493 videos, the rule moves messages that arrive at random moments out
of labelled fine-motor work (32% without the rule, 21% with it), at a
mean delay of 1.4 s. Messages at step boundaries hardly ever fall in
fine-motor work (1.5%), so the rule has almost nothing to do for them.

## 8. A second question: when to stay silent on a mistake

This part does not depend on the hand-state effect
(`reports/holoassist_wait_policy.md`). Performers fix 43% of their
mistakes alone. A self-corrected wrong action lasts 1.95 s (median), and
the instructor corrects 1.99 s (median) after a wrong action starts. A
policy of "wait, then speak if the mistake continues" therefore cannot
separate the two cases: at 20% failed corrections (silent or later than
the instructor) it speaks without need on 87% of the self-corrected
mistakes. A model that knows the kind of mistake and the history of the
session reaches 29% (interval 25% to 33%). From video, a model that may
be up to 2 s later than the instructor reaches 30%. "Failed" here means
"later than a human", not harm: the instructor's correction ends the
wrong action, so nobody knows whether the performer would have fixed it.

## 9. Limits and open work

- **Observation, not cause.** Sections 4 to 6 describe when instructors
  speak. Mistakes are also rare during fine-motor work, and a performer
  who stops may be asking for the next step. The test at fixed need
  (4.4) reduces this problem and does not remove it.
- **Labels outside HoloAssist.** Two people agree moderately (kappa
  about 0.5) on four still frames (section 6.2). At this version 5 of the
  12 label batches have fewer than two human labellers (one WTaG batch
  has none), so the intervals of section 6 are wider than they will be.
- **Labellers are not independent of the author.** They are friends of
  the author. They labelled blind, but we cannot rule out that they
  guessed what we expected.
- **No held-out test of the action group.** The fine group was defined
  on the same HoloAssist data that the ratio of 0.34 comes from
  (section 3).
- **Annotation error.** Speech times and action edges come from human
  annotation. An error of about a second could move an onset into the
  next action.
- **Scope.** The clear result is from one dataset of lab tasks with
  instructors in the room. It may not hold for other tasks, for remote
  experts or for a software assistant.
- **The furniture result is uncertain.** The human labels point the
  same way as HoloAssist, but with the agreed labels the interval of the
  pooled ratio includes 1.
- **The model does not transfer.** The hand-state classifier is trained
  on HoloAssist and is weak on other cameras and tasks.
- **The rating study is small** and uses observers: 16 raters in the
  confirmatory round, which could detect only differences of about 0.6
  points. A stronger test needs about 100 raters, or the performers
  themselves and a held message that is still correct when it is spoken.
  That is a new pre-registration.
- **Baselines.** Section 5.4 compares the timing of ProAssist from its
  released outputs; we did not rerun the model, and its HoloAssist
  outputs cover 86 to 87 videos per split. EgoVoice announced code and
  weights for November 2026; they were still not public on 2026-12-09.
  The released outputs also cover WTaG, but our WTaG labels exist only
  at sampled moments, so the test of section 4.1 cannot be applied
  there without new labels.
- **Related work** was found by keyword search, not by a systematic
  review.

## 10. Conclusion

Human instructors on HoloAssist start routine speech during screw,
unscrew and insert actions about one third as often as chance would
give, and they do not clearly hold back a correction. When they do speak during
such an action, the hands stop, but we find no clear sign of more
mistakes. With human labels, furniture assembly points the same way with
less certainty, and cooking shows no clear effect. A video model reads
the hand state well enough to improve onset prediction on HoloAssist. In a pre-registered study, observers did not clearly rate an assistant better when it held a routine message until the hands were free, and the penalty for
a held warning seen in the pilot was not seen again. That study could
only find large differences. The description of instructor behaviour
stands. Whether an assistant should follow it is not shown by our data.

## Statements

**Ethics.** The rating study and the labelling were online tasks for
volunteers, done without payment. In the second round of the rating
study, the first page explained the task, asked raters to confirm that
they were 18 or older and asked for consent. The pilot had no such
screen: its 14 raters took part after an invitation from the author. In both rounds no name, email or phone number was asked, and answers
were stored under a random id. Besides the ratings, the page recorded the
start time, the time spent on each rating, the number of plays of each
clip, the browser type and the window width. Labellers were friends of the
author who agreed to take part; they gave a name only if they wanted to
be thanked, and names are not part of the released data. The studies
were not reviewed by an ethics committee. The videos come from public
research datasets used under their licences, and we release no video
frame.

**Use of AI tools.** An AI assistant (Claude, Anthropic) wrote most of
the analysis code under the author's direction, made the preliminary
hand-state labels of section 6 (now replaced by human labels), and helped
draft and edit the text. The author chose the questions, checked the
code and the numbers against the reports, and is responsible for the
content. Every number is produced by a script in the released code.

**Data and code.** The human labels (recording, time, label; no frames)
are in `release/`; the code, the anonymous ratings and the reports are in
the same public repository (https://github.com/harshil-sri/ego-vision).
The WTaG code repository is MIT-licensed, and the video-only download we
used states no separate data licence, so for WTaG, as for the other
datasets, we release only our labels. HoloAssist, Ego-EXTRA and WTaG must be obtained from their
authors.

**Pre-registration.** `study/PREREGISTRATION.md` (pilot),
`study/PREREGISTRATION_v2.md` (second round) and
`study/label/ANALYSIS_PLAN.md` (labels), each with dated amendments, in
the public repository.

**Acknowledgements.** We thank Aditya Aarsh, Daksh Goel, Harshit Gupta,
Mrigank Rana, Naman Goel, Sagar Sukhija and Yuv Jindal, who labelled the
moments, and the anonymous raters.

**Funding and competing interests.** None.
