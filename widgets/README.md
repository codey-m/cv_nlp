# Multimodal AI widgets

The interactive widgets in the Multimodal AI courses on MIT Learn. The courses load each widget from
this folder through GitHub Pages, so every link below opens the exact page learners see inside
the lesson.

## 6.4600.1x Multimodal AI: Language Model Foundations

| Widget | Where | What it shows |
| --- | --- | --- |
| [Letter Merge](https://codey-m.github.io/cv_nlp/widgets/widget-letter-merge.html) | Unit 1 overview | Choosing a piece to reuse in a new word |
| [Robot Theatre](https://codey-m.github.io/cv_nlp/widgets/widget-separate-by-hand.html) | Unit 1, Lec. 1: Tokenization & BoW Classifiers | A director that reads words but not their order |
| [Where the probability goes](https://codey-m.github.io/cv_nlp/widgets/widget-where-the-probability-goes.html) | Unit 1, Lec. 2: Count based language models |  |
| [What text survives?](https://codey-m.github.io/cv_nlp/widgets/unit-summary-what-text-survives.html) | Unit 1, Lec. 2: Count based language models | Unit 1 synthesis: what text survives? |
| [Change the deployment mix](https://codey-m.github.io/cv_nlp/widgets/debrief-deployment-mix.html) | Unit 1, Problem Set 1 |  |
| [Signal Relay (course)](https://codey-m.github.io/cv_nlp/widgets/widget-signal-relay.html) | Unit 2 overview | Carrying a sign down the line |
| [Order and visibility](https://codey-m.github.io/cv_nlp/widgets/widget-order-and-visibility.html) | Unit 2, Lec. 4: Attention and transformers |  |
| [How context reaches a prediction](https://codey-m.github.io/cv_nlp/widgets/unit-summary-how-context-reaches-prediction.html) | Unit 2, Lec. 4: Attention and transformers | Unit 2 synthesis: how context reaches a prediction |

## 6.4600.2x Multimodal AI: Language Model Systems

| Widget | Where | What it shows |
| --- | --- | --- |
| [What decides the next word?](https://codey-m.github.io/cv_nlp/widgets/unit-summary-what-decides-the-next-word.html) | Unit 1, Lec. 2: Steering language models | Unit 1 synthesis: what decides the next word? |
| [Same check, different designs](https://codey-m.github.io/cv_nlp/widgets/case-same-check-different-designs.html) | Unit 1, Problem Set 1 |  |
| [Track where probability goes](https://codey-m.github.io/cv_nlp/widgets/debrief-decoder-probability.html) | Unit 1, Problem Set 1 |  |
| [Same check, different designs](https://codey-m.github.io/cv_nlp/widgets/debrief-missing-measurement.html) | Unit 1, Problem Set 1 |  |
| [What does it take to ship the bot?](https://codey-m.github.io/cv_nlp/widgets/unit-summary-ship-the-bot.html) | Unit 2, Lec. 5: Efficient deployment | Unit 2 synthesis: what does it take to ship the bot? |
| [Inspect the disagreements behind an accuracy gain](https://codey-m.github.io/cv_nlp/widgets/lab2-paired-disagreements.html) | Lab notebook lab2_language_model_systems.ipynb |  |

## 6.4600.4x Multimodal AI: Vision Model Systems

| Widget | Where | What it shows |
| --- | --- | --- |
| [Where did the variation go?](https://codey-m.github.io/cv_nlp/widgets/widget-where-did-the-variation-go.html) | Unit 1, Lec. 2: Pixels to pixels II; Unit 1, Problem Set 1 |  |

## 6.4600.5x Multimodal AI: Multimodal Alignment and Reasoning

| Widget | Where | What it shows |
| --- | --- | --- |
| [Crossfade](https://codey-m.github.io/cv_nlp/widgets/widget-crossfade.html) | Unit 1 overview | Crossfade: combining picture and sound |
| [How do a picture and a sentence meet?](https://codey-m.github.io/cv_nlp/widgets/unit-summary-picture-and-sentence.html) | Unit 1, Lec. 3: Large multimodal models | Unit 1 synthesis: how do a picture and a sentence meet? |
| [Stunt School](https://codey-m.github.io/cv_nlp/widgets/widget-stunt-school.html) | Unit 2 overview | Stunt School: learning a trick from rewards |
| [What is it actually rewarded for?](https://codey-m.github.io/cv_nlp/widgets/unit-summary-what-is-it-rewarded-for.html) | Unit 2, Lec. 5: Agents | Unit 2 synthesis: what is it actually rewarded for? |

## For course developers

[Visual methods catalog](https://codey-m.github.io/cv_nlp/widgets/visual-methods.html): seventeen methods with sample visuals,
worked examples, evidence requirements and source examples. Use it to design explainers,
unit summaries and views of lab evidence.

[Interaction methods catalog](https://codey-m.github.io/cv_nlp/widgets/interaction-methods.html): thirty-eight actions, each with an
opener form and a summary form, plus recipes that pair a visual method with an action. The two
catalogs link to each other through example pairings.

## Review tips

- Most widgets are one self-contained HTML file with no network requests, so a downloaded copy works too. A widget that needs a library (a 3D view, for example) loads it from `lib/` on this site, so review it from its link above.
- In the course each widget sits in a column about 880 pixels wide. Narrow the browser window to that width to see the layout learners get.

## How this folder works

Nothing here is edited by hand. Each widget is developed in the course repository, and that
repository's `docs/publish_widgets.py` copies it here and rewrites this README. A push to `main`
updates the live widget a minute or two later, with no course import. The repository name is part
of every widget address, so it must never change.

The developer catalogs have their sources in `CV_NLP/docs/` (`visual-methods.html` and
`interaction-methods.html`); the same publisher copies them here. The visual catalog began as an
adaptation of the Visual Stories methods catalog.
