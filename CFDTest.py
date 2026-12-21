########################################################
# Created on Dec. 3, 2026
# @author: Johnathan Phillips
# @email: j.s.phillips@wustl.edu
import sys
from pstats import func_strip_path

# Purpose: To unpack and analyze data from the teaching lab entanglement setup

# Scattering Detectors: P-terphenyl
# Analyzer Detectors: NaI

# Channels in use:
#   0 - P-terp west
#   1 - P-terp east
#   2 - NaI west (0 deg)
#   3 - NaI east (0 deg)
#   4 - NaI east (45 deg)
#   5 - NaI east (90 deg)
#   6 - NaI east (135 deg)
#   7 - NaI east (180 deg)
########################################################

# Import necessary modules
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.optimize import minimize
from scipy.integrate import quad
import matplotlib as mpl
from pathlib import Path
import math
from scipy.interpolate import PchipInterpolator

from scipy.stats import false_discovery_control

#from jupyter.entanglement.Photon_entanglement import label

# Some global parameters
waves = False
alldat = 0 # zero means take all data, otherwise it has val
nbins = 256

# dictionary (essentially unordered map) to get point colors right
indexcol = {}
indexcol = {0: 'black', 1: 'blue', 2: 'red', 3: 'green', 4: 'purple', 5: 'orange', 6: 'pink', 7: 'brown'}

# Subroutine to read the runfile
# Assume runfile.txt is in project directory
def GetRunPar():
    global waves, alldat

    parfile = r'runfile.txt'
    config = {}

    with open(parfile, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue #skip lines starting with #

            if "=" in line:
                key, val = line.split("=",1)
                config[key.strip()] = val.strip().strip("'\"")

    # access variables
    path = config["PATH"]
    file = r'Run' + config["RUNNUM"] + r'/RAW/' + r'SDataR_Run' + config["RUNNUM"] + r'.csv'
    #file = r'EastWest_singles_2hrs_10uCi/RAW/SDataR_EastWest_singles_2hrs_10uCi.csv'
    fpath = config["FPath"]
    cfdcorr = config["CFDCORR"].lower() == "true"
    cfdcorr_file = config["CFDCORR_SPL"]

    # get global vars
    waves = config["WAVES"].lower() == "true"
    alldat = int(config["ALLDAT"])

    # return strings for data path, data file, and figure path
    return path, file, fpath, cfdcorr,cfdcorr_file

# unpacks the data
def Unpack(name, alldat, waves):
    if alldat == 0 and waves is True:
        data = np.genfromtxt(name, skip_header = True, delimiter = ';',converters={5: lambda s: float.fromhex(s)})
    elif alldat > 0 and waves is True:
        data = np.genfromtxt(name, skip_header = True, delimiter =';', max_rows = alldat,converters={5: lambda s: float.fromhex(s)})
    elif alldat  == 0 and waves is False:
        data = np.genfromtxt(name, skip_header = True, delimiter =';', usecols = (0, 1, 2, 3, 4, 5),converters={5: lambda s: float.fromhex(s)})
    else:
        data = np.genfromtxt(name, skip_header = True, delimiter =';', max_rows = 10000, usecols = (0, 1, 2, 3, 4, 5),converters={5: lambda s: float.fromhex(s)})

    return data

def Gaus(x,a,mu,s):
    return a*np.exp(-(x-mu)**2/(2*s**2))

# for correcting the cfd time stamp if desired
def correct_timestamps_spline(time, channel, knot_file="cfd_spline_knots.txt",
                              Ts_ps=2000.0, mirror_ch1=True):
    x_knots, y_knots = np.loadtxt(knot_file, unpack=True)
    corr_spline = PchipInterpolator(x_knots, y_knots, extrapolate=False)

    time_corr = time.astype(np.float64, copy=True)

    # Channel 0
    m0 = (channel == 0)
    ft0 = time_corr[m0] % Ts_ps
    time_corr[m0] = (time_corr[m0] - ft0) + corr_spline(ft0)

    # Channel 1
    m1 = (channel == 1)
    ft1 = time_corr[m1] % Ts_ps
    if mirror_ch1:
        time_corr[m1] = (time_corr[m1] - ft1) + (Ts_ps - corr_spline(Ts_ps - ft1))
    else:
        time_corr[m1] = (time_corr[m1] - ft1) + corr_spline(ft1)

    return time_corr

def correct_timestamps_empirical(time, channel, Ts_ps=2000.0, nbins=100):
    time_corr = time.astype(np.float64, copy=True)

    for ch in (0, 1):
        m = (channel == ch)
        ft = time_corr[m] % Ts_ps

        counts, edges = np.histogram(ft, bins=nbins, range=(0.0, Ts_ps))
        cdf_ps = np.concatenate(([0.0], np.cumsum(counts) / np.sum(counts))) * Ts_ps

        # Save knots if you want to reuse them across runs:
        # np.savetxt(f"cfd_empirical_ch{ch}.txt", np.column_stack((edges, cdf_ps)))

        spl = PchipInterpolator(edges, cdf_ps, extrapolate=False)
        time_corr[m] = (time_corr[m] - ft) + spl(ft)

    return time_corr

def main():

    # open runfile
    filepath, datfile, figpath, cfdcorr, cfdcorr_file = GetRunPar()

    # make path for dat file
    datpath = Path(filepath) / Path(datfile)

    if alldat < 0:
        print("alldat cannot be negative!")
        sys.exit()

    print("**************************************************************************************************")
    print("Unpacking ", datpath)
    print("waves = ", waves, "   alldat = ", alldat)
    print("**************************************************************************************************")

    # unpack data
    data = Unpack(datpath, alldat, waves)

    print('num events = ', len(data))

    # The arrays used to store all the event information
    energy = []
    energy_short = []
    time = []
    channel = []
    traces = []
    flags = []
    chancount = [0,0,0,0,0,0,0,0]
    latestchan = [0,0,0,0,0,0,0,0]

    satevents = 0 #  Counts the number of saturated events

    # Now fill in the data
    # Check event type before the loop, don't want to loop the event type check again and again
    for i in range(len(data)):
        # skip 4095
        if data[i][5] == 16512:
            satevents +=1
            continue

        channel.append(int(data[i][1]))
        time.append(data[i][2])
        energy.append(data[i][3])

        energy_short.append(data[i][4])
        flags.append(data[i][5])
        if waves is True:
            traces.append(data[i][7:]) # probe code is 6 when waves active
        else: traces.append([0,0])
        chancount[int(data[i][1])] += 1
        latestchan[int(data[i][1])] = i


    # Convert the data into numpy arrays
    energy = np.array(energy)
    energy_short = np.array(energy_short)
    time = np.array(time)
    channel = np.array(channel)
    traces = np.array(traces)
    flags = np.array(flags)

    # correct cfd times if desired
    print(cfdcorr)
    if cfdcorr == True:
        #time = correct_timestamps_spline(time, channel, knot_file=cfdcorr_file, mirror_ch1=False)
        time = correct_timestamps_empirical(time, channel)

    # sort by times if not already done
    tsort_ind = np.argsort(time)
    time = time[tsort_ind]
    energy = energy[tsort_ind]
    energy_short = energy_short[tsort_ind]
    channel = channel[tsort_ind]
    traces = traces[tsort_ind]
    flags = flags[tsort_ind]

    # Plot fine time stamps
    # extract last 4 decimal points of each time stamp
    finetime = time % 2000

    # make built events using some large time gate
    builtE = []
    builtt = []
    builttr = []

    twindow = 1000000 # 1 us window I believe

    # find a scatterer (0 or 1) and look ahead no more than 7 hits
    # if find another scatterer outside of twindow, assume no match
    for i in range(len(energy)):
        match = False
        if channel[i] > 1: continue # skip if not scatt
        else:
            for j in range(i + 1, i + 8):
                if j == len(energy): break
                if channel[j] == channel[i]: break # skip if find another of same channel

                if channel[j] == 0 or channel[j] == 1:
                    if abs(time[j] - time[i]) <= twindow:
                        tempE = [0,0]
                        tempt = [0,0]
                        temptr = [0,0]

                        #print(time[i], ' ', time[j])

                        tempE[int(channel[i])] = energy[i]
                        tempE[int(channel[j])] = energy[j]

                        tempt[int(channel[i])] = time[i]
                        tempt[int(channel[j])] = time[j]

                        temptr[int(channel[i])] = traces[i]
                        temptr[int(channel[j])] = traces[j]

                        builtE.append(tempE)
                        builtt.append(tempt)
                        builttr.append(temptr)

                    else:
                        break

    print('num built events: ', len(builtE))

    builtE = np.array(builtE)
    builtt = np.array(builtt)
    builttr = np.array(builttr)


    # plot fine time dists
    plt.hist(builtt[:,0]%2000,bins=128)
    plt.show()
    plt.hist(builtt[:,1]%2000,bins=128)
    plt.show()

    plt.hist2d(builtt[:,0]%2000,builtt[:,0] - builtt[:,1],range=((0,2000),(-1000,1000)),bins=(50,50),cmin=1)
    #plt.ylim(3500,6000)
    plt.ylabel('Scatterer Time Difference (ps)')
    plt.xlabel('Scatterer 0 Fine Time Stamp (ps)')
    plt.colorbar(label='Counts')
    plt.show()

    plt.hist2d(builtt[:,1]%2000,builtt[:,0] - builtt[:,1],range=((0,2000),(-1000,1000)),bins=(50,50),cmin=1)
    #plt.ylim(3500,6000)
    plt.ylabel('Scatterer Time Difference (ps)')
    plt.xlabel('Scatterer 1 Fine Time Stamp (ps)')
    plt.colorbar(label='Counts')
    plt.show()

    # diagonal gate points in fine time vs fine time
    gate_mask = (builtt[:,1]%2000 <= builtt[:,0]%2000 + 750) & (builtt[:,1]%2000 >= builtt[:,0]%2000 - 750)
    builtt_diag = builtt[gate_mask]

    # fine time vs fine time
    plt.hist2d(builtt[:,0]%2000,builtt[:,1]%2000,range=((0,2000),(0,2000)),bins=(100,100),cmin=1)
    #plt.ylim(3500,6000)
    plt.xlabel('Scatterer 0 Fine Time Stamp (ps)')
    plt.ylabel('Scatterer 1 Fine Time Stamp (ps)')
    plt.colorbar(label='Counts')
    plt.show()

    # fine time vs fine time diagonal
    plt.hist2d(builtt_diag[:,0]%2000,builtt_diag[:,1]%2000,range=((0,2000),(0,2000)),bins=(100,100),cmin=1)
    #plt.ylim(3500,6000)
    plt.xlabel('Scatterer 0 Fine Time Stamp (ps)')
    plt.ylabel('Scatterer 1 Fine Time Stamp (ps)')
    plt.colorbar(label='Counts')
    plt.show()

    # t-diff cut on > 500 ps of the clock cycle
    #CC500_both = (builtt[:, 0] %2000 > 550) & (builtt[:, 0] %2000 < 1200)
    #CC500_builtt = builtt[CC500_both]
    counts, bines, patches = plt.hist(builtt[:,0] - builtt[:,1], bins=128, range=(-1000,1000))
    bincent = (bines[:-1] + bines[1:]) / 2
    popt, pcov = curve_fit(Gaus, bincent, counts, p0=[np.max(counts), np.mean(counts), np.std(counts)])
    plt.plot(bincent, Gaus(bincent, popt[0], popt[1], popt[2]),label=r'$\mu$=' + str('%.3f'%(popt[0])) + r' ps' + "\n" r'FWHM=' + str('%.3f'%(popt[2]*2.355)) + r' ps',linewidth=3)
    plt.xlabel('Scatterer Time Difference (ps)')
    plt.ylabel('Counts')
    plt.legend(loc='upper right')
    plt.show()

    counts, bines, patches = plt.hist(builtt_diag[:,0] - builtt_diag[:,1], bins=128, range=(-1000,1000))
    bincent = (bines[:-1] + bines[1:]) / 2
    popt, pcov = curve_fit(Gaus,bincent,counts,p0=[np.max(counts),np.mean(counts),np.std(counts)])
    plt.plot(bincent,Gaus(bincent,popt[0],popt[1],popt[2]),label=r'$\mu$=' + str('%.3f'%(popt[0])) + r' ps' + "\n" r'FWHM=' + str('%.3f'%(popt[2]*2.355)) + r' ps',linewidth=3)
    plt.xlabel('Scatterer Time Difference along Fine-Time Diagonal (ps)')
    plt.ylabel('Counts')
    plt.legend(loc='upper right')
    plt.show()

    # find traces in the different t-diff peaks
    mask_tlo = (builtt[:,0] - builtt[:,1]) < 4300
    mask_thi = (builtt[:,0] - builtt[:,1]) >=5000

    builttr_tlo = builttr[mask_tlo]
    builttr_thi = builttr[mask_thi]

    tracelength = len(traces[0])
    tracetime = 2*tracelength
    xtrace = np.linspace(0, tracetime, len(traces[0]))


    # Calculate the CFD trace for a given % and delay (ns)
    CFDfrac = 0.25
    CFDdelay = 4 # ns

    # Get background of each trace, first 20 points averaged
    tracebkg = np.average(traces[:,0:25],axis=1,keepdims=True)
    # Bkg subtrace traces
    bkgsub = traces - tracebkg


    # get attenuated traces
    traceatten = bkgsub*CFDfrac

    # delay and invert bkg subtraced traces
    bkgsub = -1 * bkgsub # invert
    CFDdelay_points = int(CFDdelay / 2) # 2 ns sampling
    bkgsub_shift = np.zeros_like(bkgsub)
    if CFDdelay_points == 0:
        bkgsub_shift[:] = bkgsub
    elif CFDdelay_points < len(bkgsub):
        bkgsub_shift[:,CFDdelay_points:] = bkgsub[:,:-CFDdelay_points]

    # make a cfd trace, which is the sum of the two
    CFDtrace = bkgsub_shift + traceatten

    # Plot the resulting traces
    for i in range(100):
        if channel[i] == 0:
            plt.plot(xtrace,bkgsub_shift[i])
            plt.plot(xtrace,traceatten[i]- 500)
            plt.plot(xtrace,CFDtrace[i] - 3000)
            break
    plt.xlim(0,125)
    #plt.ylim(8000,14000)
    #plt.xlabel('West good')
    plt.show()

main()