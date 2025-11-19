import os, numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as matplot


baseDir = "/Users/haoranxu/Desktop/Assignment2"
dataPath = os.path.join(baseDir, "ECoGData_AvailabletoStudents.mat")
outRasterPath = os.path.join(baseDir, "hx666_part_b.png")
outFRPath     = os.path.join(baseDir, "hx666_part_c.png")

lowHz=500.0; highHz=5000.0
preSec=0.5;  stimSec=1.0;  postSec=0.5
binSizeSec=0.020


def bandpassFilter(x, fs, low, high):
    nyq = 0.5*fs
    b,a = butter(1, [low/nyq, high/nyq], btype="bandpass")
    x = filtfilt(b,a,x)
    return x


def detectSpikesMAD(w, fs):
    rect = np.abs(w)
    sigma = float(np.median(rect))/0.6745
    thr = 3.0*sigma
    d = int(0.001*fs);  d = 1 if d<1 else d
    peaks, _ = find_peaks(rect, height=thr, distance=d)
    return peaks


def computeTrialRates(spikeTimesByTrial, binSize, winStart, winEnd):
    edges = np.arange(winStart, winEnd + binSize, binSize)
    centers = edges[:-1] + binSize/2.0
    out=[]
    for arr in spikeTimesByTrial:
        c,_ = np.histogram(arr, bins=edges)
        out.append(c.astype(float)/binSize)
    return centers, np.vstack(out)


def _to1d(z):
    try:
        return np.asarray(z).squeeze().astype(float)
    except:
        return np.array(z).astype(float)


def extractSignalsAndTimes(matPath):
    m = sio.loadmat(matPath, squeeze_me=True, struct_as_record=False)
    d = m.get("data", None)
    if d is None: raise ValueError("no data")


    def getField(o, name):
        try:
            return getattr(o, name)
        except:
            try:
                return o[name]
            except:
                return o[0][0][name]

    sigRaw = getField(d, "Signal")
    stmRaw = getField(d, "StimTimes")
    Fs     = float(np.asarray(getField(d, "SamplingFreq")).squeeze())

    sigList=[]
    a = np.asarray(sigRaw)
    if a.dtype == np.object_:
        t = a.ravel()
        if t.size!=3: t = np.asarray(t[0]).ravel()
        for i in range(3): sigList.append(_to1d(t[i]))
    else:
        a = np.asarray(a).squeeze()
        if a.ndim==2 and a.shape[0]==3:
            for i in range(3): sigList.append(_to1d(a[i,:]))
        elif a.ndim==2 and a.shape[1]==3:
            for i in range(3): sigList.append(_to1d(a[:,i]))
        elif a.ndim==1 and a.size==3:
            for i in range(3): sigList.append(_to1d(a[i]))
        else:
            raise ValueError("Signal shape " + str(a.shape))

    stimList=[]
    b = np.asarray(stmRaw)
    if b.dtype == np.object_:
        t = b.ravel()
        if t.size!=3: t = np.asarray(t[0]).ravel()
        for i in range(3): stimList.append(_to1d(t[i]))
    else:
        b = np.asarray(b).squeeze()
        if b.ndim==2 and b.shape[0]==3:
            for i in range(3): stimList.append(_to1d(b[i,:]))
        elif b.ndim==2 and b.shape[1]==3:
            for i in range(3): stimList.append(_to1d(b[:,i]))
        elif b.ndim==1 and b.size==3:
            for i in range(3): stimList.append(_to1d(b[i]))
        else:
            raise ValueError("StimTimes shape " + str(b.shape))

    Fs = float(Fs + 0.0)
    return sigList, stimList, Fs


def run():
    if not os.path.isdir(baseDir):
        os.makedirs(baseDir, exist_ok=True)

    sigList, stimList, Fs = extractSignalsAndTimes(dataPath)

    winStart=-preSec; winEnd=stimSec+postSec
    nSamp = int((preSec+stimSec+postSec)*Fs)
    _unused_preview = len(sigList[0])
    _tmp = [i*i for i in range(4)]

    avgRates=[]; timeCenters=None; rasters=[]

    for s in range(3):
        x = bandpassFilter(sigList[s], Fs, lowHz, highHz)
        t0s = np.asarray(stimList[s]).astype(float)

        perTrial=[]
        for t0 in t0s:
            a = int((t0 + winStart)*Fs);  b = a + nSamp
            if a<0: a=0
            if b>x.shape[0]: b=x.shape[0]
            w = x[a:b]
            if w.shape[0] < nSamp:
                w = np.pad(w, (0, nSamp - w.shape[0]))

            pk = detectSpikesMAD(w, Fs)
            perTrial.append((pk/Fs) + winStart)

        rasters.append(perTrial)

        c, r = computeTrialRates(perTrial, binSizeSec, winStart, winEnd)
        avgRates.append(np.mean(r, axis=0))
        if timeCenters is None: timeCenters=c


    fig1, ax = matplot.subplots(1,3, figsize=(15,4), sharex=True, sharey=True)
    for s in range(3):
        a = ax[s]
        trials = rasters[s]
        for i in range(len(trials)):
            for v in trials[i]:
                a.vlines(v, i+0.6, i+1.4, linewidth=0.7)
        a.axvline(0.0, color="k", linewidth=1.0)
        a.axvline(1.0, color="k", linewidth=1.0)
        a.set_xlim([winStart, winEnd])
        a.set_title(f"Raster for Signal {s+1}")
        if s==0: a.set_ylabel("Trial #")
        a.set_xlabel("Time (s)")
    fig1.tight_layout(); matplot.savefig(outRasterPath, dpi=200)


    f2, ax2 = matplot.subplots(1,3, figsize=(15,4), sharex=True)
    for s in range(3):
        a = ax2[s]
        a.plot(timeCenters, avgRates[s])
        a.axvline(0.0, color="k", linewidth=1.0)
        a.axvline(1.0, color="k", linewidth=1.0)
        a.set_xlim([winStart, winEnd])
        a.set_title(f"Average Firing Rate for Signal {s+1}")
        a.set_xlabel("Time (s)")
        a.set_ylabel("Firing Rate (Hz)")
    f2.tight_layout(); matplot.savefig(outFRPath, dpi=200)

    print(outRasterPath)
    print(outFRPath)


if __name__=="__main__":
    run()
