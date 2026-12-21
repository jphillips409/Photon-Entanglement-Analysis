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
from scipy.special import erfc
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

    # get global vars
    waves = config["WAVES"].lower() == "true"
    alldat = int(config["ALLDAT"])

    # return strings for data path, data file, and figure path
    return path, file, fpath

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

# build events using the time difference between channels 0 and 1
def EvtBuilder(energy,channel,time,traces,window=100000):
    # make built events using some large time gate
    builtE = []
    builtt = []
    builttr = []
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
                    if abs(time[j] - time[i]) <= window:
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

    builtE = np.array(builtE)
    builtt = np.array(builtt)
    builttr = np.array(builttr)

    return builtE, builtt, builttr

def Gaus(x,a,mu,s):
    return a*np.exp(-(x-mu)**2/(2*s**2))

# Leading edge line shape, exponentially modified gaussian
def LEShape(x,b,a,s,t0,tau):
    return b + (a/2)*np.exp((s**2/(2*tau**2)) - ((x - t0)/tau))*erfc((s/(np.sqrt(2)*tau)) - ((x - t0)/(np.sqrt(2)*s)))

# large function for fitting shape, only do if you want to fit experimental data
# Once you have the shape, just read it from pTerp_shape.txt
def FitShape():
    # open runfile
    filepath, datfile, figpath = GetRunPar()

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
    chancount = [0, 0, 0, 0, 0, 0, 0, 0]
    latestchan = [0, 0, 0, 0, 0, 0, 0, 0]

    satevents = 0  # Counts the number of saturated events

    # Now fill in the data
    # Check event type before the loop, don't want to loop the event type check again and again
    for i in range(len(data)):
        # skip 4095
        if data[i][5] == 16512:
            satevents += 1
            continue

        channel.append(int(data[i][1]))
        time.append(data[i][2])
        energy.append(data[i][3])

        energy_short.append(data[i][4])
        flags.append(data[i][5])
        if waves is True:
            traces.append(data[i][7:])  # probe code is 6 when waves active
        else:
            traces.append([0, 0])
        chancount[int(data[i][1])] += 1
        latestchan[int(data[i][1])] = i

    # Convert the data into numpy arrays
    energy = np.array(energy)
    energy_short = np.array(energy_short)
    time = np.array(time)
    channel = np.array(channel)
    traces = np.array(traces)
    flags = np.array(flags)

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
    builtE, builtt, builttr = EvtBuilder(energy, channel, time, traces)

    plt.hist(builtE[:, 0], bins=256)
    plt.show()

    print('Num built events: ', len(builtE))

    # diagonal gate points in fine time vs fine time and gate on higher energies (> 500 chans)
    gate_mask = (builtt[:, 1] % 2000 <= builtt[:, 0] % 2000 + 750) & (
                builtt[:, 1] % 2000 >= builtt[:, 0] % 2000 - 750) & (builtE[:, 0] > 500)
    builtt_diag = builtt[gate_mask]
    builtE_diag = builtE[gate_mask]
    builttr_diag = builttr[gate_mask]

    # find traces in the different t-diff peaks
    # mask_tlo = (builtt[:,0] - builtt[:,1]) < 4300
    # mask_thi = (builtt[:,0] - builtt[:,1]) >=5000

    # builttr_tlo = builttr[mask_tlo]
    # builttr_thi = builttr[mask_thi]
    #
    tracelength = len(traces[0])
    tracetime = 2 * tracelength
    xtrace = np.linspace(0, tracetime, len(traces[0]))

    # Calculate the CFD trace for a given % and delay (ns)
    CFDfrac = 0.75
    CFDdelay = 2  # ns

    # Get background of each trace, first 20 points averaged
    tracebkg = np.average(builttr_diag[:, 0, 0:15], axis=1, keepdims=True)
    # Bkg subtrace traces
    bkgsub = builttr_diag[:, 0] - tracebkg

    # average pulses in the bkgsub array
    Navg = 1000
    bkgsub_avg = np.average(bkgsub[:Navg], axis=0)

    # get attenuated traces
    traceatten = bkgsub_avg * CFDfrac

    # delay and invert bkg subtraced traces
    bkgsub_avg = -1 * bkgsub_avg  # invert
    CFDdelay_points = int(CFDdelay / 2)  # 2 ns sampling
    bkgsub_shift = np.zeros_like(bkgsub_avg)
    if CFDdelay_points == 0:
        bkgsub_shift[:] = bkgsub_avg
    elif CFDdelay_points < len(bkgsub_avg):
        bkgsub_shift[CFDdelay_points:] = bkgsub_avg[:-CFDdelay_points]

    # make a cfd trace, which is the sum of the two
    CFDtrace = bkgsub_shift + traceatten

    # Plot the resulting traces
    plt.plot(xtrace, bkgsub_shift)
    plt.plot(xtrace, traceatten)
    plt.plot(xtrace, CFDtrace)
    plt.xlim(0, 125)

    # fit attenuated trace
    popt, pcov = curve_fit(LEShape, xtrace, traceatten, p0=[0, -4000, 40, 2, 4])
    print('Pulseshape parameters: ', popt)
    plt.plot(xtrace, LEShape(xtrace, *popt))

    # plt.ylim(8000,14000)
    # plt.xlabel('West good')
    plt.show()

    # Now make a fine spectrum using the line shape
    timemax = 120  # ns
    timestep = 0.001  # 1 ps step
    num_points = int(round((timemax - 0) / timestep)) + 1
    timesamp = np.linspace(0, timemax, num_points)

    plt.plot(timesamp, LEShape(timesamp, *popt))
    plt.show()

    return

# Get the pulse shape from the text file
def GetShape():
    parfile = r'pTerp_shape.txt'
    config = {}

    shapepar = np.loadtxt(parfile,comments='#')

    # return parameters for pulse shape
    return shapepar

def main():

    # uncomment if you want to fit the shape
    # FitShape()

    # Read parameter from shape file
    shapepar = GetShape()
    print(shapepar)

    # Define time scale
    tstart = 0 # ns
    tend = 120 # ns
    tstep = 2 # ns
    tnum = int(((tend - tstart) / tstep) + 1)

    tarr = np.linspace(tstart, tend, tnum,endpoint=True)
    pulse = LEShape(tarr, *shapepar)

    plt.plot(tarr, pulse)
    plt.xlabel('Time (ps)')
    plt.ylabel('Pulse (channels)')
    plt.show()

    # now perform CFD analysis
    # 4 steps
    # 1 copy pulse and invert and delay
    # 2 attenuate original pulse
    # 3 add the two to get CFD trace

    CFDf = 0.75 # CFD fraction
    CFDd = 2 # ns delay

    # invert and delay by modifying peaking and amp parameter
    delpar = shapepar.copy()
    delpar[1] = -delpar[1] # invert amplitude
    delpar[3] = delpar[3] + CFDd # delay by shifting peaking time
    pulsedel = LEShape(tarr, *delpar) # generate new pulse

    # attenuate original pulse
    pulseatt = pulse * CFDf
    cfdtr = pulseatt + pulsedel

    plt.plot(tarr, pulseatt - 500)
    plt.plot(tarr, pulsedel)
    plt.plot(tarr, cfdtr - 5000)

    plt.xlabel('Time (ns)')
    plt.ylabel('Pulse (channels)')
    plt.show()

    # find zero crossing point
    # Determine whether the first lobe is positive or negative
    # (For a negative raw pulse, pulseatt goes negative first, so argmin is the first lobe)
    first_peak_idx = np.argmin(cfdtr)

    # Look only at the region AFTER the first lobe peak (avoids t=0 baseline noise/zeros)
    search_cfd = cfdtr[first_peak_idx:]
    search_t = tarr[first_peak_idx:]

    sign_changes = np.where(np.diff(np.signbit(search_cfd)))[0]

    if len(sign_changes) > 0:
        i0 = sign_changes[0]
        i1 = i0 + 1

        # Linear interpolation for exact zero-crossing time
        y0, y1 = search_cfd[i0], search_cfd[i1]
        t0, t1 = search_t[i0], search_t[i1]
        t_zc = t0 - y0 * (t1 - t0) / (y1 - y0)
        print(f"Zero-crossing time: {t_zc:.5f}")
    else:
        t_zc = np.nan
        print("No zero crossing found.")

    # perform loop over a clock cycle (2 ps resolution), 0 - 2 ns, to find real fine vs cfd fine
    cfdstart = 0
    cfdend = tstep#2 # ns
    cfdstep = 0.002 # ns, 2 ps resolution for fine time
    cfdnum = int((cfdend - cfdstart) / cfdstep)

    # make arrays to hold times
    cfd_rt = np.linspace(cfdstart, cfdend, cfdnum,endpoint=False) # real time
    cfd_it = np.zeros(len(cfd_rt)) # interpolated time from cfd

    # enter loop that performs cfd and finds interpolated time
    CFDf = 0.75  # CFD fraction
    CFDd = 2 # ns
    for i in range(len(cfd_rt)):
        # move pulse in time to walk across clock cycle
        newpar = shapepar.copy()
        newpar[3] = newpar[3] + cfd_rt[i]
        pulse = LEShape(tarr, *newpar)

        # invert and delay by modifying peaking and amp parameter
        delpar = newpar.copy()
        delpar[1] = -delpar[1]  # invert amplitude
        delpar[3] = delpar[3] + CFDd  # delay by shifting peaking time
        pulsedel = LEShape(tarr, *delpar)  # generate new pulse

        # attenuate original pulse
        pulseatt = pulse * CFDf
        cfdtr = pulseatt + pulsedel

        # get CFD trace
        cfdtr = pulseatt + pulsedel

        # find zero crossing point
        # Determine whether the first lobe is positive or negative
        # (For a negative raw pulse, pulseatt goes negative first, so argmin is the first lobe)
        first_peak_idx = np.argmin(cfdtr)

        # Look only at the region AFTER the first lobe peak (avoids t=0 baseline noise/zeros)
        search_cfd = cfdtr[first_peak_idx:]
        search_t = tarr[first_peak_idx:]

        sign_changes = np.where(np.diff(np.signbit(search_cfd)))[0]

        if len(sign_changes) > 0:
            i0 = sign_changes[0]
            i1 = i0 + 1

            # Linear interpolation for exact zero-crossing time
            y0, y1 = search_cfd[i0], search_cfd[i1]
            t0, t1 = search_t[i0], search_t[i1]
            t_zc = t0 - y0 * (t1 - t0) / (y1 - y0)
            cfd_it[i] = t_zc
        else:
            t_zc = -1
            cfd_it[i] = t_zc
            print("No zero crossing found.")

    # code starts the pulse at some arbitrary position in the clock cycle
    # the easiest thing to do is to rearrange the cfd_it array so that the snippet
    # starting at "0" ns is mapped to real time "0" ns
    # Find the index right after the wrap-around drop (cyclic diff also handles an already-aligned array)
    cfd_it = cfd_it % tstep

    diffs = np.diff(cfd_it, append=cfd_it[0])
    i_start = (np.argmin(diffs) + 1) % len(cfd_it)

    # Roll the post-wrap snippet to the front so real_time = 0 starts at CFD ≈ 0
    cfd_aligned = np.roll(cfd_it, -i_start)

    # plot real time vs interpolated time
    plt.plot(cfd_rt,cfd_aligned)
    plt.xlabel('Real Fine Time (ns)')
    plt.ylabel('CFD Fine Time (ns)')
    plt.show()

    # save the interpolated time to real time as a spline
    Ts_ps = tstep * 1000.0  # 2000.0 ps

    # Downsample to ~200 points and pad exact clock boundaries
    stride = max(1, len(cfd_aligned) // 200)
    x_knots = np.concatenate(([0.0], cfd_aligned[::stride] * 1000.0, [Ts_ps]))
    y_knots = np.concatenate(([0.0], cfd_rt[::stride] * 1000.0, [Ts_ps]))

    # Ensure strictly increasing x (required by PchipInterpolator)
    x_knots, idx = np.unique(x_knots, return_index=True)
    y_knots = y_knots[idx]
    # Save compact ~200-row knot table (or pass directly in memory)
    np.savetxt(r'cfd_spline_knots_Delay' + str(CFDd) + r'ns_Frac' + str(CFDf) + r'.txt', np.column_stack((x_knots, y_knots)),
               header="cfd_fine_ps real_fine_ps")

    return

main()