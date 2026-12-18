#Each model is compared with a "dumb" guess, to see if it actually learned anything or just memorized pattern

import glob
import h5py
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

#Q1's original x180 amplitude
#Errors measured relative to this val
ORIG = 0.09403904754826217

#Run data
DATA_GLOB = "data/04_power_rabi/*/ds_raw.h5"

#Runs used to test model
TEST_OFFSETS_PCT = [-8, -2, 3, 8]

#Col considered close to correct val if it's within this fraction val of correct amplitude
CLOSE_THRESHOLD = 0.025


#Get run data
def load_all_runs():
    #Read every run's .h5 file and turn it into a mega table
    #Each row in mega table is one col of every heatmap
    #X == (n_rows, 8) the 8 nums (one per pulse count)
    #size_off == how far off the col is, as a fraction (percentage)
    #run_offset == injected error of row (%) --> helps decide which rows are train/test
    #Rows from one run never split up

    X, size_off, is_close, run_offset = [], [], [], []

    #glob.glob finds every file matching the pattern; sorted keeps the order fixed
    for path in sorted(glob.glob(DATA_GLOB)):

        #Open the .h5 file and read the arrs
        #[0] removes the extra length-1 "qubit" dimension (using Q1)
        with h5py.File(path, "r") as f:
            state = f["state"][0] #Shape (8, 11) --> pulses x columns
            factor = f["amp_prefactor"][:] #The 11 multipliers: 0.90 ... 1.10
            amp = f["full_amp"][0] #The 11 real pulse amplitudes

        #Convert to volts if in mV
        if amp.max() > 1:
            amp = amp / 1000

        #d = how far each col's pulse amplitude is from the original
        #Ex) d = 0.03 == 3% too big
        d = amp / ORIG - 1

        #Injected error of this run = d at the middle column (factor 1.00)
        #(The middle col plays exactly the amplitude we saved in the file.)
        centre = np.argmin(np.abs(factor - 1.0))
        offset_pct = int(round(d[centre] * 100)) #Ex) 3 means offset of 3%

        #Go through the 11 cols of run --> turn into row of data
        for j in range(len(factor)):
            X.append(state[:, j]) #All 8 pulse counts
            size_off.append(abs(d[j])) #Only know size of error
            is_close.append(int(abs(d[j]) < CLOSE_THRESHOLD))
            run_offset.append(offset_pct)

    return (np.array(X), np.array(size_off),
            np.array(is_close), np.array(run_offset))


#Split into training and testing sets
X, size_off, is_close, run_offset = load_all_runs()

#True for rows that belong to a "hidden" test run, False for training rows
is_test = np.isin(run_offset, TEST_OFFSETS_PCT)

#Training and test sets
X_train, X_test = X[~is_test], X[is_test] #NOT test, is test
size_train, size_test = size_off[~is_test], size_off[is_test]
close_train, close_test = is_close[~is_test], is_close[is_test]

#Extra help for the model to learn
def add_features(X):
    #Lowest val: correct col never dips
    #Correct pulse stays high at every pulse count (what a close col looks like)
    #Avg val: high for good cols, lower for bad ones
    return np.column_stack([X, X.min(axis=1), X.mean(axis=1)])

X_train = add_features(X_train)
X_test = add_features(X_test)

print(f"Total rows (columns from all runs): {len(X)}")
print(f"Training rows: {len(X_train)}   (runs: "
      f"{sorted(set(run_offset[~is_test].tolist()))} %)")
print(f"Test rows:     {len(X_test)}   (runs: "
      f"{sorted(set(run_offset[is_test].tolist()))} %)")
print(f"Fraction of columns that are 'close': "
      f"train {close_train.mean():.0%}, test {close_test.mean():.0%}")
print()



#Linear Regression Model -- how far off is the col
#.fit(...) <-- (learning) sees the training cols and their true answers
lin = LinearRegression().fit(X_train, size_train)

#.predict(...) <-- guesses on cols it has never seen
#-ve guesses are cut off at 0
lin_guess = np.clip(lin.predict(X_test), 0, None)

#MAE = on avg how much % the guess is (smaller is better)
lin_mae = np.mean(np.abs(lin_guess - size_test))

#Always answer with avg size seen in training
dumb_guess = size_train.mean()
dumb_mae = np.mean(np.abs(dumb_guess - size_test))

print("LINEAR REGRESSION (predicts how far off, as %)")
print(f"  Dumb guess (always the training average): error = {dumb_mae:.2%}")
print(f"  Linear regression:                        error = {lin_mae:.2%}")
print()


#Logistic Regression -- close or far (yes/no kind of answer)
#Plain version: treats close and far mistakes equally
plain = LogisticRegression(max_iter=1000).fit(X_train, close_train)

#Balanced version: a missed close col is more harmful
balanced = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, close_train)

#Always answer with most common label in training
most_common = np.bincount(close_train).argmax()
dumb_acc = np.mean(close_test == most_common)

def report(name, pred):
    called = int(pred.sum()) #Columns model labeled as close
    found = int(((pred == 1) & (close_test == 1)).sum()) #Acc close ones that model found
    false_alarms = called - found #Model called close, but were acc far
    acc = np.mean(pred == close_test)
    print(f"  {name}: accuracy {acc:.0%}, called close {called}, "
          f"found {found} of {close_test.sum()}, false alarms {false_alarms}")

print(f"LOGISTIC REGRESSION (close = within {CLOSE_THRESHOLD:.1%}, or far)")
print(f"  Dumb guess (always the most common label): accuracy {dumb_acc:.0%}")
report("Plain   ", plain.predict(X_test))
report("Balanced", balanced.predict(X_test))

#How far off are the false alarms
pred = balanced.predict(X_test)
false_alarm = (pred == 1) & (close_test == 0)
print("  Size of each false alarm (%):", np.round(size_test[false_alarm] * 100, 1))


#Map Estimates -- Turn col guesses into an amplitude guess per run
def load_run_maps():
    #One entry per run: offset, 8x11 map, 11 amplitudes, node's fitted amplitude
    runs = []
    for path in sorted(glob.glob(DATA_GLOB)):
        with h5py.File(path, "r") as f:
            state = f["state"][0]
            factor = f["amp_prefactor"][:]
            amp = f["full_amp"][0]
            opt = f["opt_amp_prefactor"][0]
        if amp.max() > 1:
            amp = amp / 1000
        centre = np.argmin(np.abs(factor - 1.0))
        offset_pct = int(round((amp[centre] / ORIG - 1) * 100))
        fit_amp = opt * amp[centre]
        runs.append((offset_pct, state, amp, fit_amp))
    return runs

print()
print("BEST-AMPLITUDE ESTIMATE ON THE TEST RUNS (error vs. original amplitude)")
print("  run offset | node fit error | model error | oracle error | Interpolation Error")
fit_errs, model_errs, oracle_errs, interp_errs = [], [], [], []
for offset_pct, state, amp, fit_amp in load_run_maps():
    if offset_pct not in TEST_OFFSETS_PCT:
        continue
    cols = add_features(state.T) #One row per col, same clues as before
    p_close = balanced.predict_proba(cols)[:, 1] #Chance each col is close
    best = np.argmax(p_close) #Column model trusts most
    fit_err = fit_amp / ORIG - 1
    model_err = amp[best] / ORIG - 1
    fit_errs.append(abs(fit_err))
    model_errs.append(abs(model_err))
    
    #Oracle Err -- given fraction, but using whole num marking sys, closest mark (col) is whole num x
    oracle_err = np.min(np.abs(amp / ORIG - 1)) #Best any col-picker could do
    oracle_errs.append(abs(oracle_err))
    
    #Interpolation Err -- if model knows it sits between x and y, but closer to y, it can estimate a val closer to y than x
    lo, hi = max(best - 1, 0), min(best + 2, len(amp)) #Best col and its neighbors
    w = p_close[lo:hi] #How close the model thinks each is
    interp_amp = np.sum(w * amp[lo:hi]) / np.sum(w) #Weighted avg amp
    interp_err = interp_amp / ORIG - 1
    interp_errs.append(abs(interp_err))

    print(f"  {offset_pct:+4d}%      | {fit_err:+.1%}          | {model_err:+.1%}       | {oracle_err:+.1%}       | {interp_err:+.1%}")

print(f"  Average size of error: node fit {np.mean(fit_errs):.1%}, model {np.mean(model_errs):.1%}, "
      f"best possible {np.mean(oracle_errs):.1%}, interpolated {np.mean(interp_errs):.1%}")