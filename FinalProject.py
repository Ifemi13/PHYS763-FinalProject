import glob, h5py, numpy as np

ORIG = 0.09403904754826217 #Original Q1 x180 amplitude (V)

rows = []
#Get each run's offset, fit mV, and fit error
for path in sorted(glob.glob("data/04_power_rabi/*/ds_raw.h5")):
    with h5py.File(path, "r") as f:
        state  = f["state"][0] #(8 pulses, 11 amps)
        factor = f["amp_prefactor"][:] #(11,)
        amp    = f["full_amp"][0] #(11,)
        npulse = f["nb_of_pulses"][:]
        opt    = f["opt_amp_prefactor"][0]

    if amp.max() > 1: #mV --> V
        amp = amp / 1000

    mid = np.argmin(abs(factor - 1.0))
    offset = amp[mid] / ORIG - 1
    fit_amp = opt * amp[mid]
    fit_err = fit_amp / ORIG - 1

    rows.append(dict(path=path, state=state, factor=factor, amp=amp,
                     d=amp / ORIG - 1, offset=offset, fit_err=fit_err))
    print(f"{path}  offset={offset:+.1%}  fit={fit_amp*1e3:.2f} mV  fit error={fit_err:+.1%}")
    print(f"   state min/max: {state.min():.2f} / {state.max():.2f}")

print("pulse counts:", npulse) #Get pulse counts
print("state range:", state.min(), state.max())