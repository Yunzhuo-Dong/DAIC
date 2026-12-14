# Depression detection from clinical interviews on E-DAIC

Predicting PHQ-8 depression severity from the speech and transcripts of clinical interviews in the
[Extended Distress Analysis Interview Corpus (E-DAIC)](https://dcapswoz.ict.usc.edu/).

**Key results** (E-DAIC test set, 56 people; the test set was never used for training or model selection):

- **Audio.** emotion2vec embeddings of the **participant's own speech**, isolated with speaker diarization,
  reach **CCC 0.28**. That is about 2.5× the best audio model of the AVEC 2019 baseline (0.11).
- **Language model, zero-shot.** A local open-weight LLM (Qwen3.8-27B) reads the participant's transcript and
  rates the 8 PHQ-8 items without any training: **CCC 0.64**.
- **Language model, fine-tuned.** LoRA fine-tuning on the training interviews reaches **CCC 0.70**
  (AUROC 0.90 for PHQ-8 ≥ 10), on par with the best published text-only result on this test set (0.69).
  The gain over zero-shot is not significant (p = 0.33). It comes from removing the zero-shot model's
  under-prediction, not from more accurate individual predictions.

**No data is included.** E-DAIC is licensed for academic, non-commercial research only (request access at
<https://dcapswoz.ict.usc.edu/>). All models run locally; no transcript was sent to an external service.

---

## Data

- **Sessions.** 275 interviews with the virtual interviewer Ellie: 163 train / 56 dev / 56 test (AVEC 2019 split).
  The test set contains only AI-controlled interviews. Train and dev are mostly Wizard-of-Oz.
- **Label.** PHQ-8 total score (0–24), a self-report depression questionnaire, and the 8 item scores (0–3,
  train and dev only).
- **Input used here.** The audio of the whole session and the provided ASR transcript. The transcript has no
  speaker labels.

## Method

### 1. Participant speech

Each recording contains the participant, Ellie (synthetic voice from a loudspeaker) and often an
experimenter at the start.

- We run [pyannote](https://github.com/pyannote/pyannote-audio) speaker diarization
  (`speaker-diarization-community-1`).
- We then label the speakers with simple rules:
    - **Ellie**: the speaker who overlaps her scripted questions and is quieter or speaks less;
    - **experimenter**: the speaker active only in the first 2.5 min;
    - **participant**: the loudest remaining speaker.
- Check: features of the selected speech predict the participant's gender with AUROC ≈ 1.0.

The participant's turns are used both for the audio features and for the **participant transcript**
(transcript rows that overlap participant turns, with Ellie's scripted phrases removed).

### 2. Audio models

One feature vector per session, followed by ridge regression (standardised features, alpha chosen by
leave-one-out on the training data):

- **eGeMAPS**: the provided openSMILE descriptors, statistics over participant frames;
- **Praat**: F0, jitter, shimmer, HNR and intensity via parselmouth, plus speaking-rate and pause features;
- **wav2vec2-large** (`facebook/wav2vec2-large-lv60`, frozen): mean over layers and over time;
- **emotion2vec+ large** ([emotion2vec](https://github.com/ddlBoJack/emotion2vec), frozen): mean over 20 s chunks.

wav2vec2 and emotion2vec are computed on the **participant's speech only** or on the **whole recording**.

### 3. LLM: zero-shot PHQ-8 rating

The LLM plays the role of a clinician who reads the interview and fills in the questionnaire for the participant.

1. **Model.** [Qwen3.8-27B](https://huggingface.co/Qwen) (open weights, Apache-2.0), BF16, Hugging Face
   `transformers`, one H100. Thinking mode is off.
2. **Prompt.** One prompt per session:
    - a system prompt: *"You are an experienced clinical psychologist … estimate the participant's answers to the
      PHQ-8 for the last two weeks. Each item is rated 0 = not at all … 3 = nearly every day. Base every rating on
      what the participant says; when an item is not discussed, give your best estimate from the overall
      impression. Answer with JSON only."*
    - the participant transcript (about 1–5 k tokens);
    - the 8 PHQ-8 items (anhedonia, depressed mood, sleep, fatigue, appetite, self-worth, concentration,
      psychomotor);
    - the required output: `{"items": [i1, …, i8]}`.
3. **Scoring.** We do not sample text.
    - The answer is started as `{"items": [`.
    - At each item position we read the model's probabilities of the tokens "0"–"3" and take the expected
      score Σ k·p(k).
    - The most likely digit is appended, and the next item is read the same way.
    - The 8 expected scores are summed to the PHQ-8 prediction.

   Every output is valid, and the prediction is continuous and deterministic.

### 4. LLM: LoRA fine-tuning

The same prompt, answer format and scoring as in section 3, so the zero-shot model is an exact control for the
fine-tuned one.

1. **Samples.** One sample per training interview: prompt → `{"items": [true item scores]}`.
2. **Loss** at the 8 digit positions:
    - SmoothL1 between the expected and the true item scores;
    - 2 × SmoothL1 on their sum (/8);
    - 0.15 × cross-entropy on the true digit.
3. **LoRA.** Rank 16, α 32, dropout 0.05, on all linear layers of the language model (attention, linear-attention
   and MLP projections; the vision encoder stays frozen): 117 M trainable parameters (0.43 % of 27 B).
4. **Optimiser.** Muon (Newton–Schulz orthogonalised momentum, Moonlight RMS scaling), learning rate 3e-4,
   weight decay 0.01, 8 % warm-up and cosine decay, effective batch size 8, 3 epochs. About 15 min on one H100.
5. **Protocol.**
    - Train on the training set (163) and evaluate on dev.
    - Fine-tuning had to beat a calibrated zero-shot reference on dev: the zero-shot item scores of a
      generated-answer variant of section 3 (`11_llm_score.py`) + ridge, dev CCC 0.624. It reached 0.642.
    - The model was then retrained with the same settings on train + dev (219), and the test set was evaluated
      once.

### 5. Evaluation

- CCC (the AVEC metric), RMSE, MAE, and AUROC for PHQ-8 ≥ 10.
- Audio models: 5 × 5-fold cross-validation on train + dev (219 people), train → dev, train → test.
- 95 % bootstrap confidence intervals on test, and paired permutation tests for comparisons.

## Results

### Audio (ridge)

| Features | Input | CV CCC (train+dev) | Dev CCC | **Test CCC [95 % CI]** | Test RMSE |
| --- | --- | --- | --- | --- | --- |
| eGeMAPS | participant | −0.012 | −0.046 | 0.104 [0.04, 0.18] | 6.34 |
| Praat | participant | 0.053 | −0.018 | 0.128 [0.05, 0.22] | 6.32 |
| wav2vec2-large | whole recording | 0.261 | 0.174 | 0.248 [0.13, 0.38] | 5.98 |
| wav2vec2-large | participant | 0.179 | 0.052 | 0.259 [0.11, 0.40] | 6.04 |
| emotion2vec+ large | whole recording | 0.325 | 0.388 | 0.164 [−0.06, 0.38] | 6.70 |
| **emotion2vec+ large** | **participant** | **0.346** | 0.369 | **0.280 [0.11, 0.44]** | **5.99** |

### LLM (Qwen3.8-27B, participant transcript)

| Model | Dev CCC | **Test CCC [95 % CI]** | Test RMSE | Test MAE | Test AUROC | Mean prediction (true 8.1) |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot (control) | 0.598 | 0.635 [0.49, 0.75] | 4.79 | 3.60 | 0.864 | 6.6 |
| **LoRA fine-tuned** | **0.642** | **0.704 [0.55, 0.82]** | 5.05 | 3.76 | **0.903** | **7.7** |
| *Reference for model selection: zero-shot items + ridge* | *0.624* | *0.666 [0.53, 0.77]* | *4.59* | *3.65* | *0.872* | – |

The dev CCC of the fine-tuned model comes from training on train only. Its test result comes from the model
retrained on train + dev.

- Fine-tuned vs. zero-shot on test: ΔCCC +0.070, paired permutation p = 0.33 (n = 56).
- Fine-tuned vs. the calibrated reference: ΔCCC +0.039, p = 0.54.
- Fine-tuning mostly corrects the zero-shot model's under-prediction (mean 6.6 → 7.7, true 8.1) and widens the
  predictions (SD 4.5 → 6.8). This raises CCC and AUROC, but RMSE and MAE do not improve.
- Per-item dev CCC, zero-shot → fine-tuned:

  | Item | Zero-shot | Fine-tuned |
  | --- | --- | --- |
  | interest | 0.29 | 0.47 |
  | mood | 0.51 | 0.57 |
  | sleep | 0.51 | 0.56 |
  | energy | 0.34 | 0.43 |
  | appetite | 0.18 | 0.45 |
  | self-worth | 0.56 | 0.68 |
  | concentration | 0.38 | 0.37 |
  | psychomotor | 0.45 | 0.16 |

- Best LLM vs. best audio model on test: ΔCCC = +0.42. The calibrated zero-shot reference vs. emotion2vec:
  +0.386, p = 0.0012.

### Comparison with the literature (E-DAIC / AVEC 2019 test set)

| Model | Input | Test CCC | Test RMSE | Test MAE |
| --- | --- | --- | --- | --- |
| AVEC 2019 baseline, best audio model (DS-VGG) ([Ringeval et al. 2019](https://arxiv.org/abs/1907.11510)) | audio | 0.108 | – | – |
| AVEC 2019 baseline, fusion of 10 audio + video models | audio + video | 0.111 | – | – |
| Ray et al. 2019, multi-level attention ¹ | text + audio + video | 0.67 | 4.73 | 4.02 |
| Sun et al. 2022 ¹ | text + audio + video | 0.583 | – | 4.37 |
| Van Steijn et al. 2022 ¹ | text + audio | 0.62 | 6.06 | – |
| Yuan et al. 2024 ¹ | text + audio + video | 0.676 | 4.91 | 3.98 |
| QuestMF, question-wise fusion, text only ([Mandal et al. 2025](https://aclanthology.org/2025.clpsych-1.4/)) ² | text | 0.615 | – | – |
| QuestMF, question-wise fusion ² | text + audio + video | 0.662 | 5.25 | 3.95 |
| MLlm-DR, LLaMA-3-8B zero-shot ([2025](https://arxiv.org/abs/2507.05591)) | text | 0.54 | 5.55 | 4.23 |
| MLlm-DR, LLaMA-3-8B with LoRA | text | 0.69 | 5.04 | 4.04 |
| MLlm-DR, multimodal LLM | text + audio + video | 0.72 | 4.59 | 3.41 |
| Tank et al. 2024, GPT-4 two-shot ([arXiv:2407.06125](https://arxiv.org/abs/2407.06125)) ³ | text (incl. interviewer) | 0.781 | 3.98 | – |
| Lee, Han & Woo 2026, Llama-70B 23 questions + regression ([PLOS Digit. Health](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0001205)) ⁴ | text | – | – | 3.07 |
| **Ours: emotion2vec+ large, participant speech** | audio | **0.280** | 5.99 | – |
| **Ours: Qwen3.8-27B zero-shot** | text | **0.635** | 4.79 | 3.60 |
| **Ours: Qwen3.8-27B LoRA fine-tuned** | text | **0.704** | 5.05 | 3.76 |

¹ As reported by Mandal et al. 2025 (Table 1).
² Mean over 3 seeds; the best seed reaches 0.685.
³ Whisper transcripts including the interviewer's questions, run through the ChatGPT interface; not reproducible
  with open models.
⁴ Trained on DAIC-WOZ; MAE on the 56 E-DAIC test sessions; no CCC reported.

The AVEC 2019 baseline reports dev CCC 0.305 for its best audio model and 0.336 for its fusion.

## Findings

1. **What the participant says carries far more signal than how it sounds.**
    - Zero-shot, the LLM reaches test CCC 0.64 from the participant's words, and 0.70 after fine-tuning,
      against 0.28 for the best audio model.
    - The zero-shot result is above the zero-shot LLaMA-3-8B of MLlm-DR (0.54).
    - The fine-tuned model matches their text-only LoRA model (0.69, RMSE 5.04).
2. **Fine-tuning helps mainly by removing a bias.**
    - The zero-shot model under-predicts PHQ-8. Fine-tuning on 163–219 interviews moves the mean prediction close
      to the truth and spreads the predictions, which raises CCC (+0.07) and AUROC (0.86 → 0.90).
    - Individual errors do not shrink (RMSE 4.79 → 5.05), and the CCC gain is not significant on 56 test people.
    - A ridge calibration of the zero-shot item scores with only 9 parameters gives a similar CCC (0.67) with the
      lowest RMSE (4.59).
3. **The LLM does not depend on the interviewer.** In a check with generated zero-shot ratings
   (`11_llm_score.py`), the full transcript, including Ellie's follow-up questions, is only 0.01 better on test
   than the participant's words alone (0.643 vs. 0.629), well within the confidence intervals.
4. **Isolating the participant matters for audio.**
    - On the whole recording, emotion2vec falls from CV 0.33 to test 0.16; on participant speech it keeps 0.28.
    - The difference comes from sessions where the participant speaks little, which are common in the AI test
      set (CCC −0.24 in the third of test sessions with the lowest participant share).
5. **Pre-trained speech representations beat hand-crafted acoustics.**
    - eGeMAPS and Praat stay at the level of the AVEC 2019 audio baseline and predict values close to the mean.
    - Among pre-trained models, emotion2vec beats wav2vec2 in CV (0.35 vs. 0.18) and on test (0.28 vs. 0.26).
6. **Limitations.**
    - The test set has only 56 people; confidence intervals are about ±0.13.
    - The dev set (56 people) was used to choose between two fine-tuning variants: an earlier per-item variant
      (`14_finetune_llm.py`, one prompt per item) did not pass the dev criterion.
    - Several settings differ between that variant and the final one (prompt format, loss, optimiser, rank,
      epochs), so their individual effects are not separated.
    - Fine-tuning lowers the dev CCC of the psychomotor item (0.45 → 0.16).
    - Participants who answer in a few words are hard for every model.

## Repository

```
01_index.py                  session table (split, labels, paths)
01b_diarize.py               pyannote diarization (GPU)
01c_select_participant.py    participant / Ellie / experimenter labelling
02_extract.py                audio feature extraction (eGeMAPS, Praat, wav2vec2, emotion2vec, ...)
03_train.py                  ridge models, 5x5 CV, dev / test predictions
04_evaluate.py               result tables, bootstrap CIs, late fusion, permutation tests
11_llm_score.py              zero-shot PHQ-8 rating with generated answers (interviewer check, ridge reference)
13_llm_inspect.py            LLM ratings vs. true item scores, with the model's evidence sentence
14_finetune_llm.py           earlier per-item LoRA variant (did not pass dev; kept for reproducibility)
18_finetune_llm_joint.py     zero-shot control + joint 8-item LoRA fine-tuning (stages: base / dev / final)
12_text_embed.py, 15-17_*    work in progress (text embeddings, multimodal fusion); not described yet
configs/                     YAML configs (data.yaml is included by all others; ft_qwen_joint.yaml for the LLM)
edaic/                       library code (data, features, models, metrics)
slurm/                       job scripts for the TU Dresden HPC (Capella GPU / Barnard CPU)
```

Example:

```bash
# audio: emotion2vec on participant speech
python 02_extract.py --config configs/extract_e2v_plus_large_full.yaml \
    --set segments.source=diarization extractor.name=e2v_plus_large
python 03_train.py --config configs/exp_feat_ridge.yaml --set features.0.name=e2v_plus_large name=e2v_part_ridge

# LLM: zero-shot control + fine-tuning on train -> dev (one job), then train+dev -> test once
python -u 18_finetune_llm_joint.py --config configs/ft_qwen_joint.yaml --stage dev
python -u 18_finetune_llm_joint.py --config configs/ft_qwen_joint.yaml --stage final

# test evaluation
python 04_evaluate.py --split test --runs $EDAIC_RUNS/e2v_part_ridge $EDAIC_RUNS/llm_ft_qwen38_27b_f2_muon
python 04_evaluate.py --split test --compare $EDAIC_RUNS/llm_ft_qwen38_27b_f2_muon/final \
    $EDAIC_RUNS/llm_ft_qwen38_27b_f2_muon/base
```

## References

- F. Ringeval et al., "AVEC 2019 Workshop and Challenge: State-of-Mind, Detecting Depression with AI, and Cross-Cultural Affect Recognition," AVEC '19. [arXiv:1907.11510](https://arxiv.org/abs/1907.11510)
- W. Zhang et al., "MLlm-DR: Towards Explainable Depression Recognition with MultiModal Large Language Models," ACM TOMM 22(4), 2026. [arXiv:2507.05591](https://arxiv.org/abs/2507.05591)
- A. Mandal, D. Atzil-Slonim, T. Solorio, I. Gurevych, "Enhancing Depression Detection via Question-wise Modality Fusion," CLPsych 2025. <https://aclanthology.org/2025.clpsych-1.4/>
- C. Tank et al., "Depression Detection and Analysis using Large Language Models on Textual and Audio-Visual Modalities," 2024. [arXiv:2407.06125](https://arxiv.org/abs/2407.06125)
- J.-J. Lee, J. Han, C.-W. Woo, "Interpretable depression assessment using a large language model," PLOS Digital Health 5(2), 2026. [doi:10.1371/journal.pdig.0001205](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0001205)
- Z. Ma et al., "emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation," 2023. [GitHub](https://github.com/ddlBoJack/emotion2vec)
- A. Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," NeurIPS 2020.
- H. Bredin et al., pyannote.audio. <https://github.com/pyannote/pyannote-audio>
- Qwen Team, Qwen3.8 model family. <https://huggingface.co/Qwen>
- J. Liu et al., "Muon is Scalable for LLM Training" (Moonlight), 2025. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)
