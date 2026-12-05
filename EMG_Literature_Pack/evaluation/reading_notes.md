# EMG and elbow angle estimation

Reading notes from 12 studies. These 21 short summaries describe selected experiments. Use the source links and section references to read each paper in context.

## 1. Triwiyanto et al. (2018)

[Performance Analysis of the Windowing Technique on Elbow Joint Angle Estimation Using Electromyography Signal](https://doi.org/10.1088/1742-6596/1108/1/012004)

### How did a single-channel elbow study vary feature-window duration?

Four male participants performed paced elbow flexion and extension. A biceps EMG channel supplied the input and an exoskeleton-mounted potentiometer supplied the reference angle. The processing sequence included rectification, normalization, windowing, time-domain features and low-pass filtering. The authors evaluated adjacent feature windows from 50 to 500 ms in 50 ms steps and also varied overlap.

**Scope** — The window was defined in physical time for this acquisition and referred to feature extraction.

**Source location** — Methods 2.1–2.2.1; Figures 1–2

### How did duration and overlap affect estimation in this paced experiment?

Among the adjacent windows, the authors reported the best performance at 100 ms. Their overlapping-window experiment favored 10% overlap. At 100 ms, the myopulse percentage rate feature had an average RMSE of 13.56 degrees with a standard deviation of 3.53 degrees.

**Scope** — These findings concern the authors' features, mapping and paced protocol. They do not measure the best history length of a TCN or establish a universal RMS width.

**Source location** — Results; Figures 3–4 and conclusion

## 2. Song and Zhang (2016)

[Preliminary Study on Continuous Recognition of Elbow Flexion/Extension Using sEMG Signals for Bilateral Rehabilitation](https://doi.org/10.3390/s16101739)

### How was a continuous angle mapped from features of a weak biceps signal?

The authors used 256 ms EMG windows, wavelet packet decomposition and reconstruction, and a weighted summary of signal peaks. The extracted feature was linearly fitted to an angle measured with an inertial sensor.

**Scope** — The mapping uses engineered features and linear fitting. Ridge regularization and a comparison against a TCN were not part of this test.

**Source location** — Methods 2.4; Equations for weighted peaks and angle fitting

### Under what conditions was weighted-peak angle tracking evaluated?

Four participants performed the continuous slow elbow movement task. The authors show trials in which the predicted posture follows the reference and other trials in which an unstable EMG signal degrades tracking. Subject 1 had an average error below eight degrees.

**Scope** — The result below eight degrees belongs to the best subject. The motion was constrained, with no external exercise load.

**Source location** — Continuous posture experiments; Figures 16–19

## 3. Han et al. (2025)

[Continuous Estimation of sEMG-Based Upper-Limb Joint Angles in the Time–Frequency Domain Using a Scale Temporal–Channel Cross-Encoder](https://doi.org/10.3390/act14080378)

### How can feature-frame length, frame shift and model history be specified separately?

For each of eight upper-arm EMG channels, the study computed a short-time Fourier transform with a 40-sample Hann window and 10-sample hop. Seven consecutive feature frames represented one input, and the reference elbow angle corresponded to the end of that input. Together those seven frames cover 100 distinct raw sample positions.

**Scope** — The 100-position span follows from 40 + 6 times 10. These parameters belong to STFT features collected with a MYO armband.

**Source location** — Data preprocessing; equations 3–4 and Table 2

### How much did performance change when participants were held out?

The authors collected recordings from seven participants. Mean single-subject test MAE was 2.96 degrees. The main results text reports a leave-one-subject-out mean MAE of 15.62 degrees; the abstract reports 15.53. Both are approximately 15.6 degrees.

**Scope** — The paper describes random partitioning for the within-subject setting. Overlapping input construction makes the partition unit important when interpreting the score. The comparison is across evaluation scenarios.

**Source location** — Results 4; single-subject and inter-subject scenarios, Tables 3 and 5

## 4. Pang et al. (2015)

[Electromyography-Based Quantitative Representation Method for Upper-Limb Elbow Joint Angle in Sagittal Plane](https://doi.org/10.1007/s40846-015-0033-8)

### What happens when continuous biceps-based estimation is applied to small movements with holds?

The authors estimated elbow angle from a single biceps channel with subject-specific calibration, activation smoothing and switching between movement states. In a five-participant stepping task, the mean RMS errors were 5.67, 8.02 and 12.99 degrees for steps of 30, 20 and 10 degrees respectively.

**Scope** — The estimates describe controlled, individually calibrated motions. Smaller steps with holding periods proved harder in this protocol.

**Source location** — Methods 2; continuous and stepping experiments in Results 3

## 5. Sommer et al. (2018)

[Elbow Joint Angle Estimation with Surface Electromyography Using Autoregressive Models](https://doi.org/10.1109/EMBC.2018.8512512)

### Which preprocessing and model families were compared for loaded elbow movement?

Six participants moved under 0, 1.5 and 3 kg loads. EMG from three muscles was high-pass filtered at 30 Hz, rectified, smoothed at 1 Hz and normalized using peak MVC. The study compared state-space and autoregressive model families, including ARX.

**Scope** — The experiment measured MVC separately and used additional muscles. The linear dynamic model has a different structure from ordinary ridge regression.

**Source location** — Experimental Data Processing; System Modeling

### What changes when a fitted angle estimator is transferred to a different day?

In the first participant's continuous unloaded condition, the first-session RMSE was 13.73 degrees. Applying the same coefficients on another day gave 65.02 degrees. Refitting the coefficients on the second day with the original order gave 10.84 degrees.

**Scope** — This is one participant and condition. The last estimate incorporates calibration on the new session.

**Source location** — Table II, columns for unchanged and recalibrated models

## 6. Zhang et al. (2017)

[Simultaneous and Continuous Estimation of Shoulder and Elbow Kinematics from Surface EMG Signals](https://doi.org/10.3389/fnins.2017.00280)

### Did a combined feature set consistently outperform a single amplitude feature?

After band-pass filtering and multichannel decomposition, the authors evaluated features in 40 ms windows with 50% overlap. The candidates included MAV, RMS, waveform length and other statistics. The combined feature set did not consistently improve upon MAV alone, which was used for the main results.

**Scope** — The experiment predicted multiple joint angles with multichannel input. MAV and RMS are different amplitude measures.

**Source location** — Methods 2.3–2.4, paragraphs on feature extraction

## 7. Tang, Yu and Cang (2016)

[Impact of Load Variation on Joint Angle Estimation From Surface EMG Signals](https://doi.org/10.1109/TNSRE.2015.2502663)

### How much can testing at a different load change elbow-angle error?

Five participants performed elbow movements at 0, 1 and 2 kg. With one training load at a time and four-muscle RMS inputs, mean RMSE was 7.86 degrees for matching loads and 26.73 degrees for mismatched loads. Averaging all train/test load combinations gave 20.44 degrees.

**Scope** — This is a multimuscle, speed-specific comparison. Keep same-load, cross-load and overall results distinct.

**Source location** — Methods II; Results III.A, Figure 6 and Table II

### Should an EMG-only training set cover all three load conditions?

The authors compared seven training-load combinations and evaluated each against all three loads. Training a neural regressor using EMG from all three loads produced a mean RMSE of 13.54 degrees versus 20.44 degrees averaged across single-load training baselines.

**Scope** — All three test loads were represented in the pooled training condition. The paper sampled 80 percent within each load and did not report a fixed total training-data budget across combinations.

**Source location** — Methods II; Results III.B, Figure 7

### What extra information was needed to select a load-specific elbow model?

Pooling EMG alone gave 13.54 degrees mean RMSE. Adding measured force to the pooled model gave 10.47 degrees. Classifying load from force, then selecting the regressor trained for that load, gave 8.48 degrees.

**Scope** — Both force-based methods used a sensor at inference. A file's load label is a different input. In an EMG-only task, the pooled arm is the directly comparable strategy.

**Source location** — Methods II, Figures 3-4; Results III.B, Figure 8

## 8. Triwiyanto et al. (2017)

[An Investigation Into Time Domain Features of Surface Electromyography to Estimate the Elbow Joint Angle](https://doi.org/10.15598/aeee.v15i3.2177)

### Which features were compared with the same single-biceps preprocessing pipeline?

Four participants flexed and extended the elbow under a 1 kg load. The authors compared twelve features in 200 ms windows, including RMS, mean absolute value and myopulse percentage rate (MYOP), then smoothed each feature with a second-order Butterworth low-pass filter. For 10-second movement cycles, MYOP achieved RMSE 11.37 +/- 3.04 degrees and correlation 0.97 +/- 0.02.

**Scope** — The 10 seconds describe the movement cycle. The 200 ms window describes feature extraction. The ranking applies to this feature-based estimator.

**Source location** — Methods 3.2-3.4; Results, Figure 3

### Did the same EMG feature track the flexion and extension trajectories best?

Across the tested movement periods, the authors found that the WAMP feature tended to give smaller Euclidean distances during flexion, whereas MYOP had the lowest distances during extension.

**Scope** — This was a trajectory-distance analysis. It did not measure the fraction of time steps with a correctly predicted movement direction.

**Source location** — Results, Table 1 and Figure 4

## 9. Triwiyanto et al. (2018)

[Robust Features for Elbow Joint Angle Estimation Based on Electromyography](https://ijaseit.insightsociety.org/index.php/ijaseit/article/download/6495/pdf_884)

### How did feature choice affect biceps-based angle estimation under added noise?

The authors added white Gaussian noise to biceps recordings and compared twelve standard features with an RMS-thresholded variant of MYOP, using a linear Kalman filter to smooth feature outputs. They reported a median RMSE of 9 degrees for the modified feature and identified its useful robustness range as 17.96 to 60 dB.

**Scope** — The perturbation was simulated white noise. The ranking does not establish robustness to electrode movement, load changes or unseen subjects.

**Source location** — Methods II.B-C; Results, Figures 5-6

## 10. Lin et al. (2026)

[A linear-attention based network for estimating continuous upper limb movement from surface electromyography](https://doi.org/10.1038/s41598-025-30665-3)

### Did changing input normalization affect the same TCN on the same recordings?

Using eight EMG channels, the authors extracted a 100 ms amplitude feature labeled RMS, then tested a logarithmic mu-law transform. Their formula subtracts the window mean before squaring. The TCN's mean correlation was 0.8215 for the input labeled raw in Table 5 and 0.8575 with mu-law normalization.

**Scope** — The methods describe RMS extraction before normalization. These numbers concern four upper-limb outputs and do not isolate a raw-waveform versus RMS-envelope comparison.

**Source location** — Data acquisition and preprocessing, Equations 1-2; Results, Table 5

### How did a plain TCN compare with a feedforward neural network on the same upper-limb recordings?

Four repetitions per movement were used for training and two for testing. Across the joint outputs, Table 4 reports mean correlation of 0.8204 for the multilayer perceptron and 0.8575 for the TCN. Corresponding RMSE values were 7.88 and 4.40.

**Scope** — The participants contributed both training and test repetitions. The baseline was a nonlinear MLP, and the scores combine elbow and shoulder outputs.

**Source location** — Results, Tables 3-4

## 11. Liu et al. (2023)

[SE-TCN network for continuous estimation of upper limb joint angles](https://doi.org/10.3934/mbe.2023152)

### What features did a published upper-limb TCN pipeline actually receive?

The authors sampled at 1500 Hz, filtered at 20-200 Hz with a third-order Butterworth bandpass and applied a 50 Hz notch. They extracted variance, mean absolute value, RMS and median frequency on 100 ms windows with a one-sample hop.

**Scope** — The notch targeted the study's power-line interference. Transfer of filtering parameters requires the source sampling rate and knowledge of prior filtering.

**Source location** — Methods 2.1-2.3, Figure 4

### What elbow-specific result supports trying a temporal convolutional architecture?

Ten participants performed seven upper-limb movements. For elbow angle, the authors reported mean RMSE reductions of 25.0 percent relative to their feedforward backpropagation network and 36.8 percent relative to their LSTM with the squeeze-and-excitation TCN.

**Scope** — These are relative reductions for a multimuscle, feature-based SE-TCN. Plain TCN and single-channel ridge require their own comparison.

**Source location** — Abstract and model comparison; Methods 2.4

## 12. Pan, Wang and Xiang (2026)

[Lower-Limb Kinematic Reconstruction from Surface Electromyography Across Locomotor Tasks Using Shared Muscle Synergies](https://doi.org/10.3390/bioengineering13101112)

### How has a study compared ridge regression and TCN using the same EMG recordings and participant folds?

In Gait120, six model families including ridge and TCN were evaluated on 12-channel EMG using identical participant-wise outer folds. Ridge took flattened movement cycles and TCN took sequences. ExtraTrees had the lowest RMSE in 13 of 15 task-joint combinations.

**Scope** — Methodological analogy only: offline reconstruction of complete hip, knee and ankle trajectories. The paper supplies a comparison design but no ranking for causal single-biceps elbow prediction.

**Source location** — Methods 2.5-2.6; Results, Figure 4
